/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   mp3_enc.c
 * @brief  MPEG-1 Layer III CBR encoder written from ISO/IEC 11172-3 (patents expired 2017):
 *         polyphase analysis, 36-point MDCT with the sine window (long blocks only), alias
 *         butterflies, global-gain rate control (mp3_huff.c), no bit reservoir, no
 *         psychoacoustic model. Stereo is coded as two independent channels.
 *
 * Rates: 32 / 44.1 / 48 kHz natively; 16 / 22.05 / 24 kHz input is upsampled x2 first (a
 * 64-tap windowed-sinc half-band filter), since MPEG-1 has no lower rates.
 *
 * Analysis filterbank: the decoder's synthesis of subband k is h_k[n] = D[n] * cos((16 + n % 64)
 * (2k + 1) pi / 64), n < 512 (D = the standard window). The encoder uses the matched filters,
 * S_k[t] = sum_n x[32t + n] h_k[n] / A, with A = sum_k |h_k|^2 / 32, so analysis followed by the
 * standard synthesis is the identity up to the window's own aliasing. Input is prefixed with
 * 480 zeros so the first samples are reconstructed fully; decoders therefore return the signal
 * after 480 + 576 samples of lead-in (plus their own decoder delay), and the tail is flushed
 * with zeros to a whole frame.
 *
 * @status None
 * @issues - No psychoacoustic model: noise is spread evenly over the spectrum, so quality per
 *           bit is below a tuned encoder's; adequate for speech at >= 96 kbit/s.
 * @todo   None
 */
#include "audio_encode.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "mp3_internal.h"
#include "mp3_tables.h"

#define MP3_FRAME 1152
#define MP3_SLOTS_PER_GRANULE 18
#define MP3_LEAD_ZEROS 480
#define UPSAMPLE_HALF_TAPS 32    /* taps on each side of the half-band centre */

typedef struct {
    float *buf;                  /* upsampler history: input samples */
    size_t len;
} upsampler;

struct pn_mp3_encoder {
    int channels, rate, in_rate, bitrate_kbps, rate_index, bitrate_index;
    int upsample;
    float synth[32][64];         /* cos((16 + r)(2k + 1) pi / 64) * D scale, folded */
    float window[512];           /* D[n] / 65536 / A */
    float *pending[2];           /* samples waiting to fill a frame (+ the 480 lookahead) */
    size_t pending_len, pending_cap;
    float subband_prev[2][32][MP3_SLOTS_PER_GRANULE]; /* last granule, for the MDCT overlap */
    float up_hist[2][2 * UPSAMPLE_HALF_TAPS];
    float up_taps[UPSAMPLE_HALF_TAPS];
    long slot_rest;              /* 44.1 kHz padding accumulator */
};

static const int BITRATES[15] = { 0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320 };

/* ---- setup ------------------------------------------------------------------------------- */

static void init_filterbank(pn_mp3_encoder *m)
{
    double energy = 0.0, scale;

    for (int k = 0; k < 32; k++)
        for (int r = 0; r < 64; r++)
            m->synth[k][r] = (float)cos((16 + r) * (2 * k + 1) * M_PI / 64.0);
    for (int n = 0; n < 512; n++) {
        double d = pn_mp3_synth_window[n] / 65536.0;

        for (int k = 0; k < 32; k++) {
            double h = d * m->synth[k][n % 64];
            energy += h * h;
        }
    }
    scale = 32.0 / energy;
    for (int n = 0; n < 512; n++)
        m->window[n] = (float)(pn_mp3_synth_window[n] / 65536.0 * scale);
}

static void init_upsampler(pn_mp3_encoder *m)
{
    /* Odd output samples: sum_j c_j (x[n - j] + x[n + 1 + j]), c_j = sinc((j + 1/2)) * Blackman. */
    for (int j = 0; j < UPSAMPLE_HALF_TAPS; j++) {
        double t = j + 0.5, n = UPSAMPLE_HALF_TAPS + t, len = 2.0 * UPSAMPLE_HALF_TAPS;
        double sinc = sin(M_PI * t) / (M_PI * t);
        double win = 0.42 - 0.5 * cos(2 * M_PI * n / len) + 0.08 * cos(4 * M_PI * n / len);

        m->up_taps[j] = (float)(sinc * win);
    }
}

pn_mp3_encoder *pn_mp3_begin(int channels, int rate, int bitrate_kbps, int *err)
{
    pn_mp3_encoder *m;
    int out_rate = rate, up = 0, idx = -1, br = -1;

    if (rate == 16000 || rate == 22050 || rate == 24000) {
        out_rate = rate * 2;
        up = 1;
    }
    idx = out_rate == 44100 ? 0 : out_rate == 48000 ? 1 : out_rate == 32000 ? 2 : -1;
    if (bitrate_kbps == 0)
        bitrate_kbps = channels == 2 ? 192 : 128;
    for (int i = 1; i < 15; i++)
        if (BITRATES[i] == bitrate_kbps)
            br = i;
    if (channels < 1 || channels > 2 || idx < 0 || br < 0) {
        if (err)
            *err = PN_AUDIO_ERR_ARG;
        return NULL;
    }
    m = calloc(1, sizeof(*m));
    if (!m) {
        if (err)
            *err = PN_AUDIO_ERR_NOMEM;
        return NULL;
    }
    m->channels = channels;
    m->in_rate = rate;
    m->rate = out_rate;
    m->upsample = up;
    m->rate_index = idx;
    m->bitrate_index = br;
    m->bitrate_kbps = bitrate_kbps;
    init_filterbank(m);
    init_upsampler(m);
    m->pending_len = MP3_LEAD_ZEROS;
    return m;
}

/* ---- input buffering --------------------------------------------------------------------- */

static int reserve(pn_mp3_encoder *m, size_t extra)
{
    size_t need = m->pending_len + extra;

    if (need <= m->pending_cap)
        return 0;
    if (need < 2 * m->pending_cap)
        need = 2 * m->pending_cap;
    if (need < 4 * MP3_FRAME)
        need = 4 * MP3_FRAME;
    for (int c = 0; c < m->channels; c++) {
        float *grown = realloc(m->pending[c], sizeof(float) * need);

        if (!grown)
            return PN_AUDIO_ERR_NOMEM;
        if (!m->pending[c])
            memset(grown, 0, sizeof(float) * MP3_LEAD_ZEROS);
        m->pending[c] = grown;
    }
    m->pending_cap = need;
    return 0;
}

/* Append frames (interleaved), upsampled x2 when the input rate is below 32 kHz. The
 * upsampler's look-ahead delays its output by UPSAMPLE_HALF_TAPS input samples. */
static int append_input(pn_mp3_encoder *m, const float *pcm, size_t frames)
{
    int rc = reserve(m, frames * (m->upsample ? 2 : 1));

    if (rc != 0)
        return rc;
    for (size_t i = 0; i < frames; i++) {
        for (int c = 0; c < m->channels; c++) {
            float x = pcm ? pcm[i * (size_t)m->channels + (size_t)c] : 0.0f;
            float *h = m->up_hist[c];

            if (x > 1.0f)
                x = 1.0f;
            if (x < -1.0f)
                x = -1.0f;
            if (!m->upsample) {
                m->pending[c][m->pending_len] = x;
                continue;
            }
            memmove(h, h + 1, sizeof(float) * (2 * UPSAMPLE_HALF_TAPS - 1));
            h[2 * UPSAMPLE_HALF_TAPS - 1] = x;
            {
                float odd = 0.0f;
                for (int j = 0; j < UPSAMPLE_HALF_TAPS; j++)
                    odd += m->up_taps[j] * (h[UPSAMPLE_HALF_TAPS - 1 - j] + h[UPSAMPLE_HALF_TAPS + j]);
                m->pending[c][m->pending_len] = h[UPSAMPLE_HALF_TAPS - 1];
                m->pending[c][m->pending_len + 1] = odd;
            }
        }
        m->pending_len += m->upsample ? 2 : 1;
    }
    return 0;
}

/* ---- analysis + MDCT --------------------------------------------------------------------- */

static void analysis_slot(const pn_mp3_encoder *m, const float *x, float *out)
{
    float folded[64];

    for (int r = 0; r < 64; r++) {
        float acc = 0.0f;
        for (int j = 0; j < 8; j++)
            acc += m->window[r + 64 * j] * x[r + 64 * j];
        folded[r] = acc;
    }
    for (int k = 0; k < 32; k++) {
        float acc = 0.0f;
        for (int r = 0; r < 64; r++)
            acc += m->synth[k][r] * folded[r];
        out[k] = acc;
    }
}

static void mdct36(const float *z, float *out)
{
    for (int k = 0; k < 18; k++) {
        double acc = 0.0;

        for (int i = 0; i < 36; i++)
            acc += sin(M_PI / 36.0 * (i + 0.5)) * z[i] * cos(M_PI / 72.0 * (2 * i + 19) * (2 * k + 1));
        out[k] = (float)(acc / 9.0);
    }
}

/* Undo the decoder's alias-reduction butterflies (11172-3 Table B.9 coefficients). */
static void alias_encode(float *xr)
{
    static const double C[8] = { -0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037 };

    for (int sb = 1; sb < 32; sb++) {
        for (int i = 0; i < 8; i++) {
            double cs = 1.0 / sqrt(1.0 + C[i] * C[i]), ca = fabs(C[i]) * cs;
            float *d = &xr[18 * (sb - 1) + 17 - i], *u = &xr[18 * sb + i];
            double dv = *d, uv = *u;

            *d = (float)(dv * cs - uv * ca);
            *u = (float)(dv * ca + uv * cs);
        }
    }
}

/* One granule of one channel: 18 slots from x (x needs 18 * 32 + 480 samples) -> xr[576]. */
static void granule_spectrum(pn_mp3_encoder *m, int ch, const float *x, float *xr)
{
    float sub[MP3_SLOTS_PER_GRANULE][32], z[36];

    for (int s = 0; s < MP3_SLOTS_PER_GRANULE; s++)
        analysis_slot(m, x + 32 * s, sub[s]);
    for (int k = 0; k < 32; k++) {
        for (int s = 0; s < MP3_SLOTS_PER_GRANULE; s++) {
            float v = sub[s][k];

            if ((k & 1) && (s & 1))
                v = -v;               /* the decoder inverts odd slots of odd subbands */
            z[s] = m->subband_prev[ch][k][s];
            z[18 + s] = v;
            m->subband_prev[ch][k][s] = v;
        }
        mdct36(z, xr + 18 * k);
    }
    alias_encode(xr);
}

/* ---- frames ------------------------------------------------------------------------------ */

static int frame_bytes(pn_mp3_encoder *m, int *padding)
{
    long num = 144000L * m->bitrate_kbps;

    *padding = 0;
    if (m->rate_index == 0) {
        m->slot_rest += num % m->rate;
        if (m->slot_rest >= m->rate) {
            m->slot_rest -= m->rate;
            *padding = 1;
        }
    }
    return (int)(num / m->rate) + *padding;
}

static void write_side_info(mp3_bits *w, const pn_mp3_encoder *m, mp3_granule g[2][2])
{
    mp3_put(w, 0, 9);                                  /* main_data_begin: no reservoir */
    mp3_put(w, 0, m->channels == 1 ? 5 : 3);           /* private bits */
    mp3_put(w, 0, 4 * m->channels);                    /* scfsi */
    for (int gr = 0; gr < 2; gr++) {
        for (int ch = 0; ch < m->channels; ch++) {
            const mp3_granule *q = &g[gr][ch];

            mp3_put(w, (uint32_t)q->part2_3_length, 12);
            mp3_put(w, (uint32_t)q->big_values, 9);
            mp3_put(w, (uint32_t)q->global_gain, 8);
            mp3_put(w, 0, 4);                          /* scalefac_compress: slen 0 / 0 */
            mp3_put(w, 0, 1);                          /* window_switching_flag: long blocks */
            for (int r = 0; r < 3; r++)
                mp3_put(w, (uint32_t)q->table_select[r], 5);
            mp3_put(w, (uint32_t)q->region0_count, 4);
            mp3_put(w, (uint32_t)q->region1_count, 3);
            mp3_put(w, 0, 1);                          /* preflag */
            mp3_put(w, 0, 1);                          /* scalefac_scale */
            mp3_put(w, (uint32_t)q->count1_table, 1);
        }
    }
}

static int encode_frame(pn_mp3_encoder *m, size_t offset, pn_bytes *out)
{
    mp3_granule g[2][2];
    int padding, bytes = frame_bytes(m, &padding), rc;
    int side_bits = m->channels == 1 ? 136 : 256;
    int budget = (bytes * 8 - 32 - side_bits) / (2 * m->channels);
    float xr[MP3_GRANULE];
    uint8_t *frame = calloc((size_t)bytes, 1);
    mp3_bits w;

    if (!frame)
        return PN_AUDIO_ERR_NOMEM;
    for (int gr = 0; gr < 2; gr++) {
        for (int ch = 0; ch < m->channels; ch++) {
            granule_spectrum(m, ch, m->pending[ch] + offset + (size_t)gr * MP3_GRANULE, xr);
            mp3_quantize_granule(xr, m->rate_index, budget, &g[gr][ch]);
        }
    }
    w.data = frame;
    w.cap = (size_t)bytes;
    w.bitpos = 0;
    mp3_put(&w, 0xFFF, 12);
    mp3_put(&w, 1, 1);                                 /* MPEG-1 */
    mp3_put(&w, 1, 2);                                 /* Layer III */
    mp3_put(&w, 1, 1);                                 /* no CRC */
    mp3_put(&w, (uint32_t)m->bitrate_index, 4);
    mp3_put(&w, (uint32_t)m->rate_index, 2);
    mp3_put(&w, (uint32_t)padding, 1);
    mp3_put(&w, 0, 1);
    mp3_put(&w, m->channels == 1 ? 3u : 0u, 2);        /* mono / stereo */
    mp3_put(&w, 0, 2);
    mp3_put(&w, 0, 1);                                 /* copyright */
    mp3_put(&w, 1, 1);                                 /* original */
    mp3_put(&w, 0, 2);                                 /* emphasis */
    write_side_info(&w, m, g);
    for (int gr = 0; gr < 2; gr++)
        for (int ch = 0; ch < m->channels; ch++)
            mp3_write_huffman(&w, &g[gr][ch], m->rate_index);
    rc = w.bitpos <= (size_t)bytes * 8 ? pn_bytes_append(out, frame, (size_t)bytes) : PN_AUDIO_ERR_ARG;
    free(frame);
    return rc;
}

/* Encode every whole frame the buffer holds (each frame needs 480 samples of look-ahead). */
static int drain_frames(pn_mp3_encoder *m, pn_bytes *out)
{
    size_t offset = 0;
    int rc = 0;

    while (m->pending_len - offset >= MP3_FRAME + MP3_LEAD_ZEROS) {
        rc = encode_frame(m, offset, out);
        if (rc != 0)
            break;
        offset += MP3_FRAME;
    }
    if (offset) {
        for (int c = 0; c < m->channels; c++)
            memmove(m->pending[c], m->pending[c] + offset, sizeof(float) * (m->pending_len - offset));
        m->pending_len -= offset;
    }
    return rc;
}

int pn_mp3_push(pn_mp3_encoder *m, const float *pcm, size_t frames, pn_bytes *out)
{
    int rc = append_input(m, pcm, frames);

    return rc != 0 ? rc : drain_frames(m, out);
}

int pn_mp3_end(pn_mp3_encoder *m, pn_bytes *out)
{
    /* Flush the upsampler look-ahead, the filterbank look-ahead and one granule of MDCT overlap,
     * then pad with zeros to a whole frame. */
    size_t tail = (m->upsample ? UPSAMPLE_HALF_TAPS : 0) + (MP3_LEAD_ZEROS + MP3_GRANULE) /
                  (m->upsample ? 2 : 1) + 1;
    int rc = append_input(m, NULL, tail);

    if (rc == 0) {
        size_t have = m->pending_len - MP3_LEAD_ZEROS;
        size_t pad = (MP3_FRAME - have % MP3_FRAME) % MP3_FRAME;

        rc = reserve(m, pad + MP3_LEAD_ZEROS);
        if (rc == 0) {
            for (int c = 0; c < m->channels; c++)
                memset(m->pending[c] + m->pending_len, 0, sizeof(float) * (pad + MP3_LEAD_ZEROS));
            m->pending_len += pad + MP3_LEAD_ZEROS;
            rc = drain_frames(m, out);
        }
    }
    for (int c = 0; c < 2; c++)
        free(m->pending[c]);
    free(m);
    return rc;
}
