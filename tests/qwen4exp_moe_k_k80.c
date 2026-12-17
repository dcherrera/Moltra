/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/*
 * Qwen4 on the K80 with more routed experts per token: k = 8 (as trained) against k = 12 / 16 with
 * and without the Eq. 4 token alpha of "Watch Your Norms" (arXiv 2612.13386), on ONE device copy
 * (six dies: 2 TP2 stages + 2 engram dies), switching pn_qwen4exp_cuda_set_moe between arms.
 *
 * Arms are "<k>" (weights renormalized over k) or "<k>a" (token alpha: over the trained top-8's
 * mass). The first gen arm is the reference and must be "8". Three blocks, in this order:
 *   gen    per problem of problems.tsv (id, type num|code, gold integer or -, prompt; "\n" in the
 *          prompt is a newline, "\\" a backslash), per gen arm: the Qwen4 chat prompt (reasoning
 *          effort high), chunked prefill, greedy decode to <|im_end|> / EOS or max_gen tokens. Each
 *          output goes to OUT/gen_<arm>_<id>.txt. "GEN arm=.. id=.. prompt=.. out=.. think=.. done=..
 *          rep16=.. prefill_s=.. decode_s=.. decode_tps=.. e2e_s=.. answer=.. gold=.. correct=.."
 *          (num: the integer in the last \boxed{} after </think>; code: correct=-1, scored on the Mac
 *          by score_code.sh). rep16 = share of output positions whose 16-gram already occurred in
 *          the output (looping).
 *   kl     per text file: its first kl_n tokens (raw, no template) stepped on one sequence per arm
 *          (reference k = 8 on sequence 0) in lockstep; per position KL(ref || arm) of the full
 *          next-token distributions, top-1 agreement. "KL arm=.. file=.. n=.. kl_mean=.. kl_p99=..
 *          kl_max=.. top1=..". An arm "8" here must give kl 0 and top1 1 (the sanity line).
 *   speed  per gen arm: the first text file's tokens repeated to speed_len, prefill tok/s, then 128
 *          decode steps. "SPEED arm=.. prefill_tps=.. decode_tps=.. graphs=captures/replays/fails".
 * Then per-die MiB used and per arm "SUM arm=.. n=.. correct=../.. out_mean=.. think_mean=..
 * truncated=.. rep16_mean=.. decode_tps=.. e2e_mean_s=..". Every number also goes to
 * OUT/assay_<arm>.txt as "@assay metric|result" lines for `argus assay add metrics`.
 * QWEN4EXP_MOE_K_MAX must be at least the largest arm k (the scratch is sized at load).
 * Usage: qwen4exp_moe_k_k80 <model.gguf> <engram.gguf> <problems.tsv> <gen_arms 8,16a,16>
 *        <kl_arms 8,12a,16a,16> <max_gen> <kl_n> <speed_len> <dies a,b,c,d,e,f> <out_dir> <text>...
 */
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/core/bpe_pretokenize.h"
#include "../src/core/chat.h"
#include "../src/core/engine.h"
#include "../src/formats/gguf.h"
#include "../src/models/qwen4exp.h"
#include "../src/models/qwen4exp_forward_cuda.h"
#ifdef USE_CUDA
#include "cuda/fc_cuda.h"
#endif
#include "qwen4exp_finite.h"
#include "tokenizer/tokenizer.h"

#define MAX_ARMS 6
#define MAX_PROBLEMS 64
#define MAX_TEXTS 4
#define MAX_LINE 8192
#define REP_N 16

typedef struct {
    char name[8];
    int k, alpha;
    /* gen sums */
    int n, n_scored, n_correct, truncated;
    double out, think, rep, decode_tok, decode_s, e2e;
    FILE *assay;
} arm_t;

typedef struct {
    char id[16], type[8], gold[32];
    char *prompt;
} problem_t;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static int parse_arms(char *s, arm_t *a, int cap) {
    int n = 0;
    for (char *t = strtok(s, ","); t && n < cap; t = strtok(NULL, ",")) {
        char *end = NULL;
        memset(&a[n], 0, sizeof(a[n]));
        a[n].k = (int)strtol(t, &end, 10);
        a[n].alpha = end && *end == 'a';
        if (a[n].k < 1 || (end && *end && strcmp(end, "a") != 0))
            return -1;
        snprintf(a[n].name, sizeof(a[n].name), "%s", t);
        n++;
    }
    return n;
}

/* "\n" -> newline, "\\" -> backslash, anything else kept. In place. */
static void unescape(char *s) {
    char *w = s;
    for (char *r = s; *r; r++) {
        if (r[0] == '\\' && r[1] == 'n') {
            *w++ = '\n';
            r++;
        } else if (r[0] == '\\' && r[1] == '\\') {
            *w++ = '\\';
            r++;
        } else
            *w++ = *r;
    }
    *w = 0;
}

static int read_problems(const char *path, problem_t *p, int cap) {
    FILE *f = fopen(path, "r");
    if (!f)
        return -1;
    static char line[MAX_LINE];
    int n = 0;
    while (n < cap && fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *id = strtok(line, "\t"), *ty = strtok(NULL, "\t"), *gold = strtok(NULL, "\t");
        char *pr = strtok(NULL, "");
        if (!id || !ty || !gold || !pr)
            continue;
        snprintf(p[n].id, sizeof(p[n].id), "%s", id);
        snprintf(p[n].type, sizeof(p[n].type), "%s", ty);
        snprintf(p[n].gold, sizeof(p[n].gold), "%s", gold);
        p[n].prompt = strdup(pr);
        unescape(p[n].prompt);
        n++;
    }
    fclose(f);
    return n;
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = n >= 0 ? malloc((size_t)n + 1) : NULL;
    if (s && fread(s, 1, (size_t)n, f) != (size_t)n) {
        free(s);
        s = NULL;
    }
    if (s)
        s[n] = 0;
    fclose(f);
    return s;
}

static int argmax(const float *x, int V) {
    int b = 0;
    for (int i = 1; i < V; i++)
        b = x[i] > x[b] ? i : b;
    return b;
}

/* Decoded text of ids (GPT-2 byte tokens; control tokens as their text). Owned. */
static char *detok(ft_tokenizer *tok, const uint32_t *ids, int n) {
    size_t cap = 4096, len = 0;
    char *out = malloc(cap);
    if (!out)
        return NULL;
    out[0] = 0;
    for (int i = 0; i < n; i++) {
        const char *piece = ft_id_to_token(tok, (int)ids[i]);
        char *raw = piece ? gpt2_bytes_decode(piece) : NULL;
        const char *s = raw ? raw : (piece ? piece : "");
        const size_t l = strlen(s);
        if (len + l + 1 > cap) {
            while (len + l + 1 > cap)
                cap *= 2;
            char *grown = realloc(out, cap);
            if (!grown) {
                free(raw);
                free(out);
                return NULL;
            }
            out = grown;
        }
        memcpy(out + len, s, l + 1);
        len += l;
        free(raw);
    }
    return out;
}

/* The integer in the last \boxed{...} of s (commas, spaces and a $ skipped). 0 = found. */
static int boxed_int(const char *s, long long *v) {
    const char *at = NULL;
    for (const char *p = strstr(s, "\\boxed{"); p; p = strstr(p + 1, "\\boxed{"))
        at = p;
    if (!at)
        return -1;
    at += 7;
    char digits[40];
    int n = 0, neg = 0, depth = 0;   /* depth: LaTeX groups such as {,} inside the box */
    for (; *at && (*at != '}' || depth > 0) && n < 39; at++) {
        if (*at >= '0' && *at <= '9')
            digits[n++] = *at;
        else if (*at == '-' && n == 0)
            neg = 1;
        else if (*at == '{')
            depth++;
        else if (*at == '}')
            depth--;
        else if (*at != ',' && *at != ' ' && *at != '$')
            return -1;   /* not a plain integer (an expression, text) */
    }
    if (n == 0)
        return -1;
    digits[n] = 0;
    *v = strtoll(digits, NULL, 10) * (neg ? -1 : 1);
    return 0;
}

/* Share of positions t >= REP_N - 1 whose REP_N-gram ending at t occurred earlier in ids. */
static double rep_share(const uint32_t *ids, int n) {
    if (n < REP_N + 1)
        return 0.0;
    const int slots = 4 * n + 1;
    uint64_t *tab = calloc((size_t)slots, sizeof(uint64_t));
    if (!tab)
        return -1.0;
    int rep = 0, total = 0;
    for (int t = REP_N - 1; t < n; t++) {
        uint64_t h = 1469598103934665603ull;
        for (int j = t - REP_N + 1; j <= t; j++)
            h = (h ^ ids[j]) * 1099511628211ull;
        h |= 1;   /* 0 = empty slot */
        int s = (int)(h % (uint64_t)slots), seen = 0;
        while (tab[s]) {
            if (tab[s] == h) {
                seen = 1;
                break;
            }
            s = (s + 1) % slots;
        }
        if (!seen)
            tab[s] = h;
        rep += seen;
        total++;
    }
    free(tab);
    return (double)rep / total;
}

static int prefill(pn_qwen4exp_cuda *g, const uint32_t *ids, int n, int chunk, float *logits) {
    for (int at = 0; at < n; at += chunk) {
        const int c = chunk < n - at ? chunk : n - at;
        if (pn_qwen4exp_cuda_prefill(g, ids + at, c, at + c == n ? logits : NULL, NULL) != 0)
            return -1;
    }
    return 0;
}

/* log-softmax of x into lp (double) */
static void log_softmax(const float *x, double *lp, int V) {
    double mx = -DBL_MAX, sum = 0.0;
    for (int i = 0; i < V; i++)
        mx = x[i] > mx ? x[i] : mx;
    for (int i = 0; i < V; i++)
        sum += exp((double)x[i] - mx);
    const double lse = mx + log(sum);
    for (int i = 0; i < V; i++)
        lp[i] = (double)x[i] - lse;
}

static int cmp_double(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static int set_arm(pn_qwen4exp_cuda *g, const arm_t *a) {
    return pn_qwen4exp_cuda_set_moe(g, a->k, a->alpha);
}

static void assay(arm_t *a, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void assay(arm_t *a, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (a->assay) {
        vfprintf(a->assay, fmt, ap);
        fflush(a->assay);
    }
    va_end(ap);
}

/* --selftest: the parsers on fixtures (no model, no device). 0 = all pass. */
static int selftest(void) {
    long long v = 0;
    int bad = 0;
    bad |= boxed_int("so \\boxed{12} then \\boxed{1,729}.", &v) != 0 || v != 1729;
    bad |= boxed_int("\\boxed{ -42 }", &v) != 0 || v != -42;
    bad |= boxed_int("\\boxed{$443{,}793$}", &v) != 0 || v != 443793;
    bad |= boxed_int("\\boxed{2^{10}}", &v) == 0;   /* an expression is no answer */
    bad |= boxed_int("the answer is 7", &v) == 0;
    uint32_t loop[64], fresh[64];
    for (int i = 0; i < 64; i++) {
        loop[i] = (uint32_t)(i % 8);
        fresh[i] = (uint32_t)i;
    }
    bad |= rep_share(fresh, 64) != 0.0;
    bad |= rep_share(loop, 64) < 0.8;
    char esc[] = "a\\nb\\\\boxed";
    unescape(esc);
    bad |= strcmp(esc, "a\nb\\boxed") != 0;
    arm_t a[MAX_ARMS];
    char arms[] = "8,16a,12";
    bad |= parse_arms(arms, a, MAX_ARMS) != 3 || a[1].k != 16 || !a[1].alpha || a[2].alpha;
    char badarms[] = "8,16b";
    bad |= parse_arms(badarms, a, MAX_ARMS) != -1;
    printf("selftest %s\n", bad ? "FAIL" : "PASS");
    return bad;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0)
        return selftest();
    if (argc < 12) {
        fprintf(stderr, "usage: %s model engram problems gen_arms kl_arms max_gen kl_n speed_len "
                "dies out_dir text...\n", argv[0]);
        return 2;
    }
    static problem_t prob[MAX_PROBLEMS];
    arm_t gen[MAX_ARMS], kla[MAX_ARMS];
    int dies[6], nd = 0;
    const int np = read_problems(argv[3], prob, MAX_PROBLEMS);
    const int ng = parse_arms(argv[4], gen, MAX_ARMS), nk = parse_arms(argv[5], kla, MAX_ARMS);
    const int max_gen = atoi(argv[6]), kl_n = atoi(argv[7]), speed_len = atoi(argv[8]);
    for (char *s = argv[9]; *s && nd < 6;) {
        dies[nd++] = (int)strtol(s, &s, 10);
        if (*s == ',')
            s++;
    }
    const char *out_dir = argv[10];
    const int n_text = argc - 11 < MAX_TEXTS ? argc - 11 : MAX_TEXTS;
    if (np < 0 || ng < 1 || nk < 0 || gen[0].k != 8 || gen[0].alpha || max_gen < 1 || kl_n < 0 ||
        speed_len < 0 || nd != 6) {
        fprintf(stderr, "bad arguments (problems %d, gen arms %d, kl arms %d, dies %d)\n", np, ng, nk, nd);
        return 2;
    }
    int kmax = 8;
    for (int i = 0; i < ng; i++)
        kmax = gen[i].k > kmax ? gen[i].k : kmax;
    for (int i = 0; i < nk; i++)
        kmax = kla[i].k > kmax ? kla[i].k : kmax;
    char kbuf[16];
    snprintf(kbuf, sizeof(kbuf), "%d", kmax);
    setenv("QWEN4EXP_MOE_K_MAX", kbuf, 1);

    pn_gguf_file *gg = pn_gguf_open(argv[1]);
    ft_tokenizer *tok = gg ? pn_tokenizer_from_gguf(gg) : NULL;
    pn_qwen4exp_model *m = tok ? pn_qwen4exp_load(gg, argv[2]) : NULL;
    if (!m) {
        fprintf(stderr, "model or tokenizer load failed\n");
        return 1;
    }
    const int V = m->hp.n_vocab;
    const int stop[3] = { ft_token_to_id(tok, "<|im_end|>"), ft_token_to_id(tok, "<|endoftext|>"),
                          ft_eos_id(tok) };
    const int think_close = ft_token_to_id(tok, "</think>");
    printf("vocab %d, stop ids %d %d %d, </think> %d, k max %d\n", V, stop[0], stop[1], stop[2],
           think_close, kmax);

    /* the texts, tokenized raw */
    uint32_t *text_ids[MAX_TEXTS] = { 0 };
    int text_n[MAX_TEXTS] = { 0 };
    for (int i = 0; i < n_text; i++) {
        char *s = read_file(argv[11 + i]);
        int n = 0;
        int *ids = s ? pn_bpe_encode(tok, s, &n) : NULL;
        free(s);
        if (!ids || n < 1) {
            fprintf(stderr, "cannot read or tokenize %s\n", argv[11 + i]);
            return 1;
        }
        text_ids[i] = malloc((size_t)n * sizeof(uint32_t));
        for (int j = 0; j < n; j++)
            text_ids[i][j] = (uint32_t)ids[j];
        text_n[i] = n;
        free(ids);
        printf("text %s: %d tokens\n", argv[11 + i], n);
    }

    int longest = 0;
    uint32_t *pids[MAX_PROBLEMS];
    int pn[MAX_PROBLEMS];
    for (int i = 0; i < np; i++) {
        pn_token_seq q = pn_chat_format_first(PN_CHAT_QWEN4, tok, NULL, prob[i].prompt);
        pids[i] = q.tokens;
        pn[i] = q.n_tokens;
        longest = pn[i] > longest ? pn[i] : longest;
    }
    int cap = longest + max_gen + 1;
    cap = speed_len + 129 > cap ? speed_len + 129 : cap;
    cap = kl_n + 1 > cap ? kl_n + 1 : cap;
    cap = (cap + 255) / 256 * 256;

    pn_qwen4exp_cuda_opts o;
    memset(&o, 0, sizeof(o));
    o.n_stage = 2;
    o.n_rank = 2;
    o.n_engram = 2;
    for (int i = 0; i < 4; i++)
        o.stage_device[i] = dies[i];
    o.engram_device[0] = dies[4];
    o.engram_device[1] = dies[5];
    o.idx_f16 = 1;
    o.kv_type = pn_qwen4exp_kv_parse("f16");
    o.cap = cap;
    const double tl = now();
    pn_qwen4exp_cuda *g = pn_qwen4exp_cuda_new(m, &o);
    if (!g) {
        fprintf(stderr, "device copy failed (cap %d)\n", cap);
        return 1;
    }
    printf("loaded cap %d kv f16 in %.1f s\n", cap, now() - tl);
    for (int a = 0; a < ng; a++) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/assay_%s.txt", out_dir, gen[a].name);
        gen[a].assay = fopen(path, "w");
    }
    for (int a = 0; a < nk; a++) {
        kla[a].assay = NULL;
        for (int b = 0; b < ng; b++)
            if (strcmp(kla[a].name, gen[b].name) == 0)
                kla[a].assay = gen[b].assay;
        if (!kla[a].assay) {
            char path[1024];
            snprintf(path, sizeof(path), "%s/assay_%s.txt", out_dir, kla[a].name);
            kla[a].assay = fopen(path, "w");
        }
    }
    fflush(stdout);

    float *lg = malloc((size_t)V * sizeof(float)), *lg2 = malloc((size_t)V * sizeof(float));
    double *lpr = malloc((size_t)V * sizeof(double)), *lpa = malloc((size_t)V * sizeof(double));
    uint32_t *ids = malloc((size_t)max_gen * sizeof(uint32_t));
    if (!lg || !lg2 || !lpr || !lpa || !ids)
        return 1;
    int fail = 0;

    /* ---- gen ---- */
    for (int i = 0; i < np && !fail; i++)
        for (int a = 0; a < ng && !fail; a++) {
            arm_t *A = &gen[a];
            if (set_arm(g, A) != 0 || pn_qwen4exp_cuda_select(g, 0) != 0 || pn_qwen4exp_cuda_reset(g) != 0) {
                fail = 1;
                break;
            }
            const double t0 = now();
            if (prefill(g, pids[i], pn[i], PN_QWEN4EXP_CUDA_CHUNK, lg) != 0) {
                fail = 1;
                break;
            }
            const double t1 = now();
            int n = 0, done = 0, think = -1;
            while (n < max_gen) {
                if (qwen4exp_first_nonfinite(lg, (size_t)V) >= 0) {
                    fprintf(stderr, "arm %s %s: non-finite logits at %d\n", A->name, prob[i].id, n);
                    fail = 1;
                    break;
                }
                const int b = argmax(lg, V);
                ids[n++] = (uint32_t)b;
                if (b == think_close && think < 0)
                    think = n;
                if (b == stop[0] || b == stop[1] || b == stop[2]) {
                    done = 1;
                    break;
                }
                if (n < max_gen && pn_qwen4exp_cuda_step(g, (uint32_t)b, lg, NULL) != 0) {
                    fail = 1;
                    break;
                }
            }
            const double t2 = now();
            if (fail)
                break;
            char *text = detok(tok, ids, n);
            char path[1024];
            snprintf(path, sizeof(path), "%s/gen_%s_%s.txt", out_dir, A->name, prob[i].id);
            FILE *f = fopen(path, "w");
            if (f && text) {
                fputs(text, f);
                fclose(f);
            } else if (f)
                fclose(f);
            const char *after = text ? strstr(text, "</think>") : NULL;
            for (const char *p = after; p; p = strstr(p + 1, "</think>"))
                after = p;
            long long ans = 0;
            const int is_num = strcmp(prob[i].type, "num") == 0;
            const int got = is_num && text && boxed_int(after ? after : text, &ans) == 0;
            const int correct = !is_num ? -1 : got && ans == strtoll(prob[i].gold, NULL, 10);
            const double rep = rep_share(ids, n), dec_s = t2 - t1, e2e = t2 - t0;
            const double tps = n > 1 ? (n - 1) / dec_s : 0.0;
            char ansbuf[32];
            snprintf(ansbuf, sizeof(ansbuf), got ? "%lld" : "none", ans);
            printf("GEN arm=%s id=%s prompt=%d out=%d think=%d done=%d rep16=%.4f prefill_s=%.2f "
                   "decode_s=%.1f decode_tps=%.3f e2e_s=%.1f answer=%s gold=%s correct=%d\n", A->name,
                   prob[i].id, pn[i], n, think, done, rep, t1 - t0, dec_s, tps, e2e, ansbuf,
                   prob[i].gold, correct);
            assay(A, "@assay metric step=%d out_tokens=%d think_tokens=%d finished=%d rep16=%.4f "
                     "decode_tps=%.3f e2e_s=%.1f%s%s\n", i + 1, n, think, done, rep, tps, e2e,
                  is_num ? " correct=" : "", is_num ? (correct ? "1" : "0") : "");
            fflush(stdout);
            A->n++;
            A->out += n;
            A->think += think > 0 ? think : n;
            A->truncated += !done;
            A->rep += rep;
            A->decode_tok += n > 1 ? n - 1 : 0;
            A->decode_s += dec_s;
            A->e2e += e2e;
            if (is_num) {
                A->n_scored++;
                A->n_correct += correct;
            }
            free(text);
        }

    /* ---- kl ---- */
    const arm_t ref = { .name = "8", .k = 8, .alpha = 0 };
    if (!fail && nk > 0 && kl_n > 0 && pn_qwen4exp_cuda_seqs(g, nk + 1) != 0)
        fail = 1;
    /* k switches every step here, and each switch drops the decode graphs: run direct (same bits) */
    const char *genv = getenv("PN_QWEN4_GRAPH");
    const int graphs_on = !(genv && genv[0] == '0');
    if (nk > 0 && kl_n > 0)
        pn_qwen4exp_cuda_set_graphs(g, 0);
    double *kls = malloc((size_t)(kl_n > 0 ? kl_n : 1) * sizeof(double));
    for (int ti = 0; ti < n_text && nk > 0 && kl_n > 0 && !fail; ti++) {
        const int n = kl_n < text_n[ti] ? kl_n : text_n[ti];
        double *kl_sum = calloc((size_t)nk, sizeof(double)), *kl_max = calloc((size_t)nk, sizeof(double));
        int *top1 = calloc((size_t)nk, sizeof(int));
        double **per = calloc((size_t)nk, sizeof(double *));
        for (int a = 0; a < nk; a++)
            per[a] = malloc((size_t)n * sizeof(double));
        for (int s = 0; s <= nk && !fail; s++)
            fail = pn_qwen4exp_cuda_select(g, s) != 0 || pn_qwen4exp_cuda_reset(g) != 0;
        const double t0 = now();
        for (int t = 0; t < n && !fail; t++) {
            if (set_arm(g, &ref) != 0 || pn_qwen4exp_cuda_select(g, 0) != 0 ||
                pn_qwen4exp_cuda_step(g, text_ids[ti][t], lg, NULL) != 0) {
                fail = 1;
                break;
            }
            log_softmax(lg, lpr, V);
            const int rtop = argmax(lg, V);
            for (int a = 0; a < nk && !fail; a++) {
                if (set_arm(g, &kla[a]) != 0 || pn_qwen4exp_cuda_select(g, a + 1) != 0 ||
                    pn_qwen4exp_cuda_step(g, text_ids[ti][t], lg2, NULL) != 0) {
                    fail = 1;
                    break;
                }
                log_softmax(lg2, lpa, V);
                double kl = 0.0;
                for (int v = 0; v < V; v++)
                    kl += exp(lpr[v]) * (lpr[v] - lpa[v]);
                kl = kl > 0.0 ? kl : 0.0;
                per[a][t] = kl;
                kl_sum[a] += kl;
                kl_max[a] = kl > kl_max[a] ? kl : kl_max[a];
                top1[a] += argmax(lg2, V) == rtop;
            }
        }
        const double t1 = now();
        for (int a = 0; a < nk && !fail; a++) {
            memcpy(kls, per[a], (size_t)n * sizeof(double));
            qsort(kls, (size_t)n, sizeof(double), cmp_double);
            const double p99 = kls[(int)(0.99 * (n - 1))];
            printf("KL arm=%s file=%d n=%d kl_mean=%.6g kl_p99=%.6g kl_max=%.6g top1=%.4f (%.0f s)\n",
                   kla[a].name, ti, n, kl_sum[a] / n, p99, kl_max[a], (double)top1[a] / n, t1 - t0);
            assay(&kla[a], "@assay metric step=%d kl_mean=%.6g kl_p99=%.6g kl_max=%.6g top1=%.4f\n",
                  1000 + ti, kl_sum[a] / n, p99, kl_max[a], (double)top1[a] / n);
        }
        for (int a = 0; a < nk; a++)
            free(per[a]);
        free(per);
        free(kl_sum);
        free(kl_max);
        free(top1);
        fflush(stdout);
    }
    free(kls);
    if (nk > 0 && kl_n > 0)
        pn_qwen4exp_cuda_set_graphs(g, graphs_on);

    /* ---- speed ---- */
    if (!fail && speed_len > 0 && n_text > 0) {
        uint32_t *sp = malloc((size_t)speed_len * sizeof(uint32_t));
        for (int i = 0; i < speed_len; i++)
            sp[i] = text_ids[0][i % text_n[0]];
        for (int a = 0; a < ng && !fail; a++) {
            if (set_arm(g, &gen[a]) != 0 || pn_qwen4exp_cuda_select(g, 0) != 0 ||
                pn_qwen4exp_cuda_reset(g) != 0) {
                fail = 1;
                break;
            }
            const double t0 = now();
            fail = prefill(g, sp, speed_len, PN_QWEN4EXP_CUDA_CHUNK, lg) != 0;
            const double t1 = now();
            for (int s = 0; s < 128 && !fail; s++)
                fail = pn_qwen4exp_cuda_step(g, (uint32_t)argmax(lg, V), lg, NULL) != 0;
            const double t2 = now();
            if (fail)
                break;
            unsigned long long gc = 0, gr = 0, gf = 0;
            pn_qwen4exp_cuda_graph_stats(g, &gc, &gr, &gf);
            printf("SPEED arm=%s L=%d prefill_tps=%.2f decode_tps=%.3f graphs=%llu/%llu/%llu\n", gen[a].name,
                   speed_len, speed_len / (t1 - t0), 128.0 / (t2 - t1), gc, gr, gf);
            assay(&gen[a], "@assay result prefill_tps_%d=%.2f decode_tps_%d=%.3f\n", speed_len,
                  speed_len / (t1 - t0), speed_len, 128.0 / (t2 - t1));
            fflush(stdout);
        }
        free(sp);
    }

    /* ---- memory, sums ---- */
    size_t most = 0;
#ifdef USE_CUDA
    for (int d = 0; d < 6; d++) {
        size_t free_b = 0, total_b = 0;
        if (fc_cuda_probe_device(dies[d], &free_b, &total_b) == 0) {
            printf("  die %d: %zu MiB used of %zu\n", dies[d], (total_b - free_b) >> 20, total_b >> 20);
            most = (total_b - free_b) >> 20 > most ? (total_b - free_b) >> 20 : most;
        }
    }
#endif
    for (int a = 0; a < ng; a++) {
        arm_t *A = &gen[a];
        if (A->n == 0)
            continue;
        printf("SUM arm=%s n=%d correct=%d/%d out_mean=%.1f think_mean=%.1f truncated=%d rep16_mean=%.4f "
               "decode_tps=%.3f e2e_mean_s=%.1f\n", A->name, A->n, A->n_correct, A->n_scored,
               A->out / A->n, A->think / A->n, A->truncated, A->rep / A->n,
               A->decode_s > 0 ? A->decode_tok / A->decode_s : 0.0, A->e2e / A->n);
        assay(A, "@assay result n=%d correct=%d scored=%d accuracy=%.4f out_mean=%.1f think_mean=%.1f "
                 "truncated=%d rep16_mean=%.4f decode_tps=%.3f e2e_mean_s=%.1f die_mib_max=%zu\n", A->n,
              A->n_correct, A->n_scored, A->n_scored ? (double)A->n_correct / A->n_scored : 0.0,
              A->out / A->n, A->think / A->n, A->truncated, A->rep / A->n,
              A->decode_s > 0 ? A->decode_tok / A->decode_s : 0.0, A->e2e / A->n, most);
    }
    printf("RESULT %s\n", fail ? "FAIL (see above)" : "DONE");
    for (int a = 0; a < ng; a++)
        if (gen[a].assay)
            fclose(gen[a].assay);
    for (int a = 0; a < nk; a++) {
        int shared = 0;
        for (int b = 0; b < ng; b++)
            shared |= kla[a].assay == gen[b].assay;
        if (kla[a].assay && !shared)
            fclose(kla[a].assay);
    }
    pn_qwen4exp_cuda_free(g);
    pn_qwen4exp_free(m);
    pn_gguf_close(gg);
    return fail;
}
