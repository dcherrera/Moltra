/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * The plain double-precision ACE-Step DiT reference for test_acestep_dit.c, written from the layer math
 * (AceStepDiTLayer.forward and the decoder head), one loop per formula, sharing no code with src/.
 */

/* y[rows][out] = x[rows][in] W[out][in]^NT (+ b) */
static void ref_linear(const double *x, int rows, int in, const double *w, const double *b, int out, double *y)
{
    for (int r = 0; r < rows; r++)
        for (int o = 0; o < out; o++) {
            double a = b ? b[o] : 0;
            for (int i = 0; i < in; i++)
                a += x[r * in + i] * w[o * in + i];
            y[r * out + o] = a;
        }
}

static double silu(double v)
{
    return v / (1 + exp(-v));
}

static void ref_rms(double *x, int rows, int d, const double *g)
{
    for (int r = 0; r < rows; r++) {
        double s = 0;
        for (int i = 0; i < d; i++)
            s += x[r * d + i] * x[r * d + i];
        const double k = 1 / sqrt(s / d + 1e-6);
        for (int i = 0; i < d; i++)
            x[r * d + i] *= k * g[i];
    }
}

/* time_embed: sinusoid of t*1000 ([cos | sin], 128 frequencies), linear_1, SiLU, linear_2 = temb; SiLU, proj. */
static void ref_temb(const char *p, double t, double *temb, double *tproj)
{
    double s[256], a[H], e[H];
    for (int k = 0; k < 128; k++) {
        const double fr = exp(-log(10000.0) * k / 128);
        s[k] = cos(t * 1000 * fr);
        s[128 + k] = sin(t * 1000 * fr);
    }
    char n[2][80];
    snprintf(n[0], 80, "%s.linear_1.weight", p), snprintf(n[1], 80, "%s.linear_1.bias", p);
    ref_linear(s, 1, 256, V(n[0], 0), V(n[1], 0), H, a);
    for (int i = 0; i < H; i++)
        a[i] = silu(a[i]);
    snprintf(n[0], 80, "%s.linear_2.weight", p), snprintf(n[1], 80, "%s.linear_2.bias", p);
    ref_linear(a, 1, H, V(n[0], 0), V(n[1], 0), H, temb);
    for (int i = 0; i < H; i++)
        e[i] = silu(temb[i]);
    snprintf(n[0], 80, "%s.time_proj.weight", p), snprintf(n[1], 80, "%s.time_proj.bias", p);
    ref_linear(e, 1, H, V(n[0], 0), V(n[1], 0), 6 * H, tproj);
}

/* Per-head RMSNorm, then NEOX RoPE at position = row (rope on/off). x is [rows][heads][HD]. */
static void ref_heads(double *x, int rows, int heads, const double *g, int rope)
{
    for (int r = 0; r < rows; r++)
        for (int h = 0; h < heads; h++) {
            double *v = x + (r * heads + h) * HD;
            ref_rms(v, 1, HD, g);
            if (!rope)
                continue;
            for (int i = 0; i < HD / 2; i++) {
                const double ang = r * pow(1e6, -2.0 * i / HD), a = v[i], b = v[i + HD / 2];
                v[i] = a * cos(ang) - b * sin(ang);
                v[i + HD / 2] = b * cos(ang) + a * sin(ang);
            }
        }
}

/* out[rq][NH*HD] = softmax(q k^NT / sqrt(HD)) v, kv head = h / (NH / NKV), keys beyond +-win masked (win < 0: none). */
static void ref_attn(const double *q, int rq, const double *k, const double *v, int rk, int win, double *out)
{
    for (int i = 0; i < rq; i++)
        for (int h = 0; h < NH; h++) {
            const int g = h / (NH / NKV);
            double sc[64], mx = -1e300, sum = 0;
            for (int j = 0; j < rk; j++) {
                double d = 0;
                for (int e = 0; e < HD; e++)
                    d += q[(i * NH + h) * HD + e] * k[(j * NKV + g) * HD + e];
                sc[j] = (win >= 0 && abs(i - j) > win) ? -1e300 : d / sqrt((double)HD);
                mx = fmax(mx, sc[j]);
            }
            for (int j = 0; j < rk; j++)
                sum += (sc[j] = sc[j] <= -1e299 ? 0 : exp(sc[j] - mx));
            for (int e = 0; e < HD; e++) {
                double a = 0;
                for (int j = 0; j < rk; j++)
                    a += sc[j] / sum * v[(j * NKV + g) * HD + e];
                out[(i * NH + h) * HD + e] = a;
            }
        }
}

static void ref_forward(const float *x_in, const float *enc_in, double t, double *vel)
{
    double temb[H], tproj[6 * H], tr[H], tpr[6 * H];
    ref_temb("decoder.time_embed", t, temb, tproj);
    ref_temb("decoder.time_embed_r", 0.0, tr, tpr);
    for (int i = 0; i < H; i++)
        temb[i] += tr[i];
    for (int i = 0; i < 6 * H; i++)
        tproj[i] += tpr[i];

    /* proj_in: Conv1d kernel 2 stride 2 over the zero-padded frames */
    double h[NS * H], xpad[2 * NS * IN] = { 0 };
    for (int i = 0; i < NT * IN; i++)
        xpad[i] = x_in[i];
    const double *wi = V("decoder.proj_in.1.weight", 0), *bi = V("decoder.proj_in.1.bias", 0);
    for (int s = 0; s < NS; s++)
        for (int o = 0; o < H; o++) {
            double a = bi[o];
            for (int c = 0; c < IN; c++)
                for (int k = 0; k < 2; k++)
                    a += wi[(o * IN + c) * 2 + k] * xpad[(2 * s + k) * IN + c];
            h[s * H + o] = a;
        }
    double enc[ER * ED], ce[ER * H];
    for (int i = 0; i < ER * ED; i++)
        enc[i] = enc_in[i];
    ref_linear(enc, ER, ED, V("decoder.condition_embedder.weight", 0), V("decoder.condition_embedder.bias", 0), H, ce);

    for (int l = 0; l < NL; l++) {
        double ad[6 * H], n[NS * H], q[NS * NH * HD], k[ER * NKV * HD], v[ER * NKV * HD], att[NS * NH * HD], o[NS * H];
        const double *sst = V("decoder.layers.%d.scale_shift_table", l);
        for (int i = 0; i < 6 * H; i++)
            ad[i] = sst[i] + tproj[i];
        const double *shift = ad, *scale = ad + H, *gate = ad + 2 * H, *cshift = ad + 3 * H, *cscale = ad + 4 * H,
                     *cgate = ad + 5 * H;
        /* self-attention */
        memcpy(n, h, sizeof(n));
        ref_rms(n, NS, H, V("decoder.layers.%d.self_attn_norm.weight", l));
        for (int s = 0; s < NS; s++)
            for (int i = 0; i < H; i++)
                n[s * H + i] = n[s * H + i] * (1 + scale[i]) + shift[i];
        ref_linear(n, NS, H, V("decoder.layers.%d.self_attn.q_proj.weight", l), NULL, NH * HD, q);
        ref_linear(n, NS, H, V("decoder.layers.%d.self_attn.k_proj.weight", l), NULL, NKV * HD, k);
        ref_linear(n, NS, H, V("decoder.layers.%d.self_attn.v_proj.weight", l), NULL, NKV * HD, v);
        ref_heads(q, NS, NH, V("decoder.layers.%d.self_attn.q_norm.weight", l), 1);
        ref_heads(k, NS, NKV, V("decoder.layers.%d.self_attn.k_norm.weight", l), 1);
        ref_attn(q, NS, k, v, NS, l == 0 ? WIN : -1, att);
        ref_linear(att, NS, NH * HD, V("decoder.layers.%d.self_attn.o_proj.weight", l), NULL, H, o);
        for (int s = 0; s < NS; s++)
            for (int i = 0; i < H; i++)
                h[s * H + i] += gate[i] * o[s * H + i];
        /* cross-attention: no RoPE, no gate */
        memcpy(n, h, sizeof(n));
        ref_rms(n, NS, H, V("decoder.layers.%d.cross_attn_norm.weight", l));
        ref_linear(n, NS, H, V("decoder.layers.%d.cross_attn.q_proj.weight", l), NULL, NH * HD, q);
        ref_linear(ce, ER, H, V("decoder.layers.%d.cross_attn.k_proj.weight", l), NULL, NKV * HD, k);
        ref_linear(ce, ER, H, V("decoder.layers.%d.cross_attn.v_proj.weight", l), NULL, NKV * HD, v);
        ref_heads(q, NS, NH, V("decoder.layers.%d.cross_attn.q_norm.weight", l), 0);
        ref_heads(k, ER, NKV, V("decoder.layers.%d.cross_attn.k_norm.weight", l), 0);
        ref_attn(q, NS, k, v, ER, -1, att);
        ref_linear(att, NS, NH * HD, V("decoder.layers.%d.cross_attn.o_proj.weight", l), NULL, H, o);
        for (int i = 0; i < NS * H; i++)
            h[i] += o[i];
        /* MLP */
        double g[NS * FF], u[NS * FF];
        memcpy(n, h, sizeof(n));
        ref_rms(n, NS, H, V("decoder.layers.%d.mlp_norm.weight", l));
        for (int s = 0; s < NS; s++)
            for (int i = 0; i < H; i++)
                n[s * H + i] = n[s * H + i] * (1 + cscale[i]) + cshift[i];
        ref_linear(n, NS, H, V("decoder.layers.%d.mlp.gate_proj.weight", l), NULL, FF, g);
        ref_linear(n, NS, H, V("decoder.layers.%d.mlp.up_proj.weight", l), NULL, FF, u);
        for (int i = 0; i < NS * FF; i++)
            g[i] = silu(g[i]) * u[i];
        ref_linear(g, NS, FF, V("decoder.layers.%d.mlp.down_proj.weight", l), NULL, H, o);
        for (int s = 0; s < NS; s++)
            for (int i = 0; i < H; i++)
                h[s * H + i] += cgate[i] * o[s * H + i];
    }
    /* head: norm_out with (shift, scale) = table + temb, ConvTranspose1d kernel 2 stride 2, crop to NT */
    const double *oss = V("decoder.scale_shift_table", 0), *wo = V("decoder.proj_out.1.weight", 0),
                 *bo = V("decoder.proj_out.1.bias", 0);
    ref_rms(h, NS, H, V("decoder.norm_out.weight", 0));
    for (int s = 0; s < NS; s++)
        for (int i = 0; i < H; i++)
            h[s * H + i] = h[s * H + i] * (1 + oss[H + i] + temb[i]) + oss[i] + temb[i];
    for (int s = 0; s < NS; s++)
        for (int k = 0; k < 2; k++) {
            if (2 * s + k >= NT)
                continue;
            for (int c = 0; c < OUT; c++) {
                double a = bo[c];
                for (int i = 0; i < H; i++)
                    a += h[s * H + i] * wo[(i * OUT + c) * 2 + k];
                vel[(2 * s + k) * OUT + c] = a;
            }
        }
}
