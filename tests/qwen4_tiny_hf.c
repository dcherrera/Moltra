/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 converter plan 0.3 fixture: a tiny Hugging Face-format Qwen4 checkpoint (BF16
 * safetensors in 2 shards + index) with the real config's keys at tiny sizes (text_config
 * values patched at depth 1) and the real tokenizer-compat/ files; random weights from a fixed
 * seed. Our converter and llama.cpp's convert_hf_to_gguf.py both read it
 * (tests/host/qwen4_convert_tiny_gate.sh).
 * Usage: qwen4_tiny_hf <real hf_meta dir> <out dir>
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "safetensors/safetensors.h"

enum { L = 8, E = 64, NH = 4, NKV = 2, HD = 32, NE = 8, FF = 32, KH = 2, VH = 4, KD = 16, VD = 16,
       HC = 4, LR = 8, IH = 2, ID = 32, HCD = HC * E, CONV = 2 * KH * KD + VH * VD, VAL = VH * VD };

static uint64_t g_seed = 20261203;
static fs_writer *g_w[2];
static FILE *g_index;
static int g_first = 1;
static long g_vocab;

static char *slurp(const char *path, long *n) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    *n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)*n + 1);
    if (b && fread(b, 1, (size_t)*n, f) != (size_t)*n) {
        free(b);
        b = NULL;
    }
    if (b)
        b[*n] = 0;
    fclose(f);
    return b;
}

static int copy_file(const char *from, const char *to) {
    long n = 0;
    char *b = slurp(from, &n);
    FILE *f = b ? fopen(to, "wb") : NULL;
    int rc = f && fwrite(b, 1, (size_t)n, f) == (size_t)n ? 0 : -1;
    if (f)
        fclose(f);
    free(b);
    return rc;
}

/* Replace the value of "key" at depth 1 of the object starting at text[obj] ('{'). */
static char *patch(char *text, size_t obj, const char *key, const char *val) {
    int depth = 0, in_str = 0;
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    for (size_t i = obj; text[i]; i++) {
        const char c = text[i];
        if (in_str) {
            if (c == '\\')
                i++;
            else if (c == '"')
                in_str = 0;
            continue;
        }
        if (c == '{' || c == '[')
            depth++;
        else if (c == '}' || c == ']') {
            if (--depth == 0)
                break;
        } else if (c == '"' && depth == 1 && strncmp(text + i, pat, strlen(pat)) == 0) {
            size_t v = i + strlen(pat);
            while (text[v] == ':' || text[v] == ' ')
                v++;
            size_t e = v;
            int d = 0;
            do {   /* scalar to ',' / '\n' / '}', or a bracketed value to its close */
                if (text[e] == '[' || text[e] == '{')
                    d++;
                else if (text[e] == ']' || text[e] == '}')
                    d--;
                e++;
            } while (text[e] && (d > 0 || (text[e] != ',' && text[e] != '\n' && text[e] != '}')));
            const size_t len = strlen(text), nv = strlen(val);
            char *out = malloc(len - (e - v) + nv + 1);
            memcpy(out, text, v);
            memcpy(out + v, val, nv);
            memcpy(out + v + nv, text + e, len - e + 1);
            free(text);
            return out;
        } else if (c == '"')
            in_str = 1;
    }
    fprintf(stderr, "qwen4_tiny_hf: key %s not found in text_config\n", key);
    return text;
}

static int write_config(const char *meta, const char *out) {
    char path[1024];
    long n = 0;
    snprintf(path, sizeof(path), "%s/config.json", meta);
    char *t = slurp(path, &n);
    if (!t)
        return -1;
    static const char *const kv[][2] = {
        { "num_hidden_layers", "8" }, { "hidden_size", "64" }, { "num_attention_heads", "4" },
        { "num_key_value_heads", "2" }, { "head_dim", "32" }, { "num_experts", "8" },
        { "num_experts_per_tok", "2" }, { "moe_intermediate_size", "32" },
        { "shared_expert_intermediate_size", "32" }, { "linear_num_key_heads", "2" },
        { "linear_num_value_heads", "4" }, { "linear_key_head_dim", "16" },
        { "linear_value_head_dim", "16" }, { "hc_lowrank", "8" }, { "indexer_n_heads", "2" },
        { "indexer_head_dim", "32" }, { "indexer_budget", "8" }, { "heads_per_ngram", "1" },
        { "ple_embed_dim", "64" }, { "split_ngram_parts", "4" },
        { "layer_types", "[\"linear_attention\", \"linear_attention\", \"linear_attention\", "
                         "\"full_attention\", \"linear_attention\", \"linear_attention\", "
                         "\"linear_attention\", \"full_attention\"]" },
    };
    for (size_t i = 0; i < sizeof(kv) / sizeof(kv[0]); i++)
        t = patch(t, (size_t)(strstr(t, "\"text_config\"") - t) + 14, kv[i][0], kv[i][1]);
    char *rp = strstr(t, "\"rope_parameters\"");
    if (rp)
        t = patch(t, (size_t)(strchr(rp, '{') - t), "mrope_section", "[2, 1, 1]");
    char *vs = strstr(t, "\"vocab_size\"");
    g_vocab = vs ? strtol(strchr(vs, ':') + 1, NULL, 10) : 0;
    snprintf(path, sizeof(path), "%s/config.json", out);
    FILE *f = fopen(path, "wb");
    int rc = f && fputs(t, f) >= 0 ? 0 : -1;
    if (f)
        fclose(f);
    free(t);
    return rc;
}

static float gauss(void) {
    uint64_t z = (g_seed += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    const double u1 = ((double)(z >> 11) + 0.5) / 9007199254740992.0;
    const double u2 = (double)(z & 0x7FF) / 2048.0;
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2));
}

/* A BF16 tensor of random values (scale) into shard 0 or 1, listed in the index. */
static void w(int shard, const char *name, float scale, int nd, int64_t a, int64_t b, int64_t c) {
    const int64_t shape[3] = { a, b, c };
    size_t n = 1;
    for (int i = 0; i < nd; i++)
        n *= (size_t)shape[i];
    uint16_t *d = malloc(n * sizeof(uint16_t));
    for (size_t i = 0; d && i < n; i++) {
        float f = gauss() * scale;
        uint32_t u;
        memcpy(&u, &f, 4);
        d[i] = (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }
    fs_writer_add_tensor(g_w[shard], name, FS_DTYPE_BF16, shape, nd, d);
    free(d);
    fprintf(g_index, "%s    \"%s\": \"model-0000%d-of-00002.safetensors\"", g_first ? "" : ",\n", name,
            shard + 1);
    g_first = 0;
}

static void i64(int shard, const char *name, const int64_t *v, int64_t n) {
    fs_writer_add_tensor(g_w[shard], name, FS_DTYPE_I64, &n, 1, v);
    fprintf(g_index, ",\n    \"%s\": \"model-0000%d-of-00002.safetensors\"", name, shard + 1);
}

#define N(...) (snprintf(nm, sizeof(nm), __VA_ARGS__), nm)

static void hc(int sh, const char *pre, const char *mod) {
    char nm[160];
    w(sh, N("%s%s.hc_norm.weight", pre, mod), 0.1f, 1, HCD, 1, 1);
    w(sh, N("%s%s.input_mix_weight_down.weight", pre, mod), 0.1f, 2, LR, HCD, 1);
    w(sh, N("%s%s.input_mix_weight_up.weight", pre, mod), 0.1f, 2, HCD, LR, 1);
    w(sh, N("%s%s.block_inject_weight.weight", pre, mod), 0.1f, 2, HC, HCD, 1);
}

static void full_attn(int sh, const char *pre) {
    char nm[160];
    w(sh, N("%sself_attn.q_proj.weight", pre), 0.1f, 2, 2 * HD * NH, E, 1);
    w(sh, N("%sself_attn.k_proj.weight", pre), 0.1f, 2, HD * NKV, E, 1);
    w(sh, N("%sself_attn.v_proj.weight", pre), 0.1f, 2, HD * NKV, E, 1);
    w(sh, N("%sself_attn.o_proj.weight", pre), 0.1f, 2, E, HD * NH, 1);
    w(sh, N("%sself_attn.q_norm.weight", pre), 0.1f, 1, HD, 1, 1);
    w(sh, N("%sself_attn.k_norm.weight", pre), 0.1f, 1, HD, 1, 1);
    w(sh, N("%sself_attn.indexer.index_qk_proj.weight", pre), 0.1f, 2, (IH + 1) * ID, E, 1);
    w(sh, N("%sself_attn.indexer.q_layernorm.weight", pre), 0.1f, 1, ID, 1, 1);
    w(sh, N("%sself_attn.indexer.k_layernorm.weight", pre), 0.1f, 1, ID, 1, 1);
}

static void mlp(int sh, const char *pre) {
    char nm[160];
    w(sh, N("%smlp.gate.weight", pre), 0.1f, 2, NE, E, 1);
    w(sh, N("%smlp.experts.gate_up_proj", pre), 0.1f, 3, NE, 2 * FF, E);
    w(sh, N("%smlp.experts.down_proj", pre), 0.1f, 3, NE, E, FF);
    w(sh, N("%smlp.shared_expert.gate_proj.weight", pre), 0.1f, 2, FF, E, 1);
    w(sh, N("%smlp.shared_expert.up_proj.weight", pre), 0.1f, 2, FF, E, 1);
    w(sh, N("%smlp.shared_expert.down_proj.weight", pre), 0.1f, 2, E, FF, 1);
    w(sh, N("%smlp.shared_expert_gate.weight", pre), 0.1f, 2, 1, E, 1);
}

static void linear_attn(int sh, const char *pre) {
    char nm[160];
    w(sh, N("%slinear_attn.A_log", pre), 1.0f, 1, VH, 1, 1);
    w(sh, N("%slinear_attn.conv1d.weight", pre), 0.1f, 3, CONV, 1, 4);
    w(sh, N("%slinear_attn.dt_bias", pre), 0.1f, 1, VH, 1, 1);
    w(sh, N("%slinear_attn.in_proj_a.weight", pre), 0.1f, 2, VH, E, 1);
    w(sh, N("%slinear_attn.in_proj_b.weight", pre), 0.1f, 2, VH, E, 1);
    w(sh, N("%slinear_attn.in_proj_qkv.weight", pre), 0.1f, 2, CONV, E, 1);
    w(sh, N("%slinear_attn.in_proj_z.weight", pre), 0.1f, 2, VAL, E, 1);
    w(sh, N("%slinear_attn.norm.weight", pre), 0.1f, 1, VD, 1, 1);
    w(sh, N("%slinear_attn.out_proj.weight", pre), 0.1f, 2, E, VAL, 1);
}

static void mixer(int sh, const char *pre) {
    char nm[160];
    w(sh, N("%shyper_connection_mixer.hc_norm.weight", pre), 0.1f, 1, HCD, 1, 1);
    w(sh, N("%shyper_connection_mixer.input_mix_weight_down.weight", pre), 0.1f, 2, LR, HCD, 1);
    w(sh, N("%shyper_connection_mixer.input_mix_weight_up.weight", pre), 0.1f, 2, HCD, LR, 1);
}

static void tensors(void) {
    char nm[160], pre[96];
    const char *P = "model.language_model.";
    w(0, N("%sembed_tokens.weight", P), 0.1f, 2, g_vocab, E, 1);
    w(0, "lm_head.weight", 0.1f, 2, g_vocab, E, 1);
    mixer(0, P);
    for (int il = 0; il < L; il++) {
        const int sh = il >= L / 2;
        snprintf(pre, sizeof(pre), "%slayers.%d.", P, il);
        hc(sh, pre, "attn_hyper_connection");
        hc(sh, pre, "mlp_hyper_connection");
        if ((il + 1) % 4)
            linear_attn(sh, pre);
        else
            full_attn(sh, pre);
        mlp(sh, pre);
    }
    snprintf(pre, sizeof(pre), "%slayers.1.ple.", P);
    w(0, N("%skey_proj.weight", pre), 0.1f, 2, HCD, E, 1);
    w(0, N("%svalue_proj.weight", pre), 0.1f, 2, E, E, 1);
    w(0, N("%snorm_key.weight", pre), 0.1f, 1, HCD, 1, 1);
    w(0, N("%snorm_query.weight", pre), 0.1f, 1, HCD, 1, 1);
    w(0, N("%snorm_conv.weight", pre), 0.1f, 1, HCD, 1, 1);
    w(0, N("%sconv1d.weight", pre), 0.1f, 3, HCD, 1, 4);
    for (int s = 0; s < 4; s++)
        w(s >= 2, N("%sple_embedding.ngram_embedding.shard_%d.weight", pre, s), 0.1f, 2, 1024, E / 2, 1);
    static const int64_t mult[3] = { 23703573157769, 20109073645365, 8052911324071 };
    static const int64_t off[2] = { 0, 2003 }, voc[2] = { 2003, 2011 };
    i64(0, N("%sple_embedding.layer_multipliers", pre), mult, 3);
    i64(0, N("%sple_embedding.ngram_heads_offsets", pre), off, 2);
    i64(0, N("%sple_embedding.ngram_heads_vocab_sizes", pre), voc, 2);
    w(1, "mtp.fc_embedding.weight", 0.1f, 2, E, E, 1);
    w(1, "mtp.fc_hidden.weight", 0.1f, 2, E, E, 1);
    w(1, "mtp.pre_fc_norm_embedding.weight", 0.1f, 1, E, 1, 1);
    w(1, "mtp.pre_fc_norm_hidden.weight", 0.1f, 1, HCD, 1, 1);
    mixer(1, "mtp.");
    hc(1, "mtp.layers.0.", "attn_hyper_connection");
    hc(1, "mtp.layers.0.", "mlp_hyper_connection");
    full_attn(1, "mtp.layers.0.");
    mlp(1, "mtp.layers.0.");
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <real hf_meta dir> <out dir>\n", argv[0]);
        return 2;
    }
    const char *meta = argv[1], *out = argv[2];
    char a[1024], b[1024];
    snprintf(a, sizeof(a), "%s/tokenizer-compat", out);
    mkdir(out, 0755);
    mkdir(a, 0755);
    static const char *const files[] = { "generation_config.json", "tokenizer_config.json",
        "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json",
        "tokenizer-compat/chat_template.jinja" };
    for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
        snprintf(a, sizeof(a), "%s/%s", meta, files[i]);
        snprintf(b, sizeof(b), "%s/%s", out, files[i]);
        if (copy_file(a, b) != 0) {
            fprintf(stderr, "qwen4_tiny_hf: cannot copy %s\n", a);
            return 1;
        }
    }
    if (write_config(meta, out) != 0 || g_vocab <= 0)
        return 1;
    snprintf(a, sizeof(a), "%s/model.safetensors.index.json", out);
    g_index = fopen(a, "w");
    g_w[0] = fs_writer_new();
    g_w[1] = fs_writer_new();
    if (!g_index || !g_w[0] || !g_w[1])
        return 1;
    fprintf(g_index, "{\n  \"metadata\": {},\n  \"weight_map\": {\n");
    tensors();
    fprintf(g_index, "\n  }\n}\n");
    fclose(g_index);
    for (int s = 0; s < 2; s++) {
        snprintf(a, sizeof(a), "%s/model-0000%d-of-00002.safetensors", out, s + 1);
        fs_writer_add_metadata(g_w[s], "format", "pt");
        if (!fs_writer_save(g_w[s], a))
            return 1;
        fs_writer_free(g_w[s]);
    }
    printf("%s: tiny Qwen4 checkpoint, vocab %ld\n", out, g_vocab);
    return 0;
}
