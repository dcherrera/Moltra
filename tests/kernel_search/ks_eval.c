/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/* ks_eval — the kernel search's evaluator. Runs on a CUDA box inside a scheduler job.
 *
 * Each candidate is one foundry module's PTX (e.g. matvec_q3k.ptx built from a patched
 * matvec_q3k.cu). The bench binary is the SAME for every arm; foundry's FC_PTX_DIR override
 * swaps the module at load. Per candidate:
 *
 *   gate 0  the candidate PTX differs from the base PTX of that module (identical = a broken
 *           variant build, never a result);
 *   gate 1  the run's log shows the override loaded with the candidate's FNV-1a (else the run
 *           measured the embedded kernel);
 *   gate 2  kernel rung (optional, `set kgate`): a harness run under the candidate's PTX must
 *           print the same output digest as under the base PTX;
 *   gate 3  model rung: the full-logit FNV-1a digest of DIGEST pass 1 (greedy decode at depth,
 *           fixed seeded prompt) equals the base run's;
 *   fitness median per-user decode tok/s over the timed passes, divided by the mean of the two
 *           base runs that bracket it (base runs every `base_every` candidates).
 *
 * Plan file (one directive per line, # comments):
 *   set bench <path>        bench_depth_qwen35
 *   set model <path>
 *   set depth <n>           set ngen <n>        set passes <n> (timed, after the digest pass)
 *   set base_every <n>      set base_ptx <dir>  (the build's regenerated PTX set)
 *   set kgate <cmd>         optional; run as `<cmd> <outfile>`, must print "KGATE digest=<hex>"
 *   cand <name> <module> <ptx path> <source diff hash> [VAR=value ...]
 *        module "-" (and ptx "-"): an env-only candidate (a launch-shape knob); gates 0-1 do
 *        not apply and a pass is "PASS_ENV". The VAR=value words are set for that run only.
 *        KS_BENCH=<path> runs that candidate on its own bench binary (host launch changes); it
 *        must differ from the base bench (else G0_SAME_BENCH).
 *        module "a,b" with ptx "pa,pb" overrides several modules at once (a combination); each
 *        file must differ from its base and every one must show up loaded.
 *
 * Writes <out>/ledger.tsv (one row per run) and <out>/runs/<n>-<name>.{out,err}; prints @assay
 * lines (metric step=<candidate index>). Exit 0 when every base run agreed with the first.
 *
 * Build: cc -O2 -o build/ks/ks_eval tests/kernel_search/ks_eval.c -lm
 * Run:   ks_eval <plan> <out dir> */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define MAXC 128
#define MAXP 16

typedef struct { char name[64], module[128], ptx[1024], diff[24], env[512]; } cand_t;

static char bench[512], model[512], base_ptx[512], kgate[1024];
static int depth = 8192, ngen = 129, passes = 3, base_every = 2;
static cand_t cand[MAXC];
static int ncand;
static char out_dir[512];
static FILE *ledger;
static int run_no;

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int read_file(const char *path, unsigned char **buf, long *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    *n = ftell(f);
    fseek(f, 0, SEEK_SET);
    *buf = malloc((size_t)*n + 1);
    if (!*buf || fread(*buf, 1, (size_t)*n, f) != (size_t)*n) { fclose(f); return -1; }
    fclose(f);
    return 0;
}

static uint64_t fnv_file(const char *path, long *bytes)
{
    unsigned char *b;
    long n;
    if (read_file(path, &b, &n)) return 0;
    uint64_t h = 1469598103934665603ULL;
    for (long i = 0; i < n; i++)
        h = (h ^ b[i]) * 1099511628211ULL;
    free(b);
    if (bytes) *bytes = n;
    return h;
}

static int same_file(const char *a, const char *b)
{
    unsigned char *x, *y;
    long nx, ny;
    if (read_file(a, &x, &nx)) return -1;
    if (read_file(b, &y, &ny)) { free(x); return -1; }
    int same = nx == ny && memcmp(x, y, (size_t)nx) == 0;
    free(x);
    free(y);
    return same;
}

/* Every hash in `want` (space-separated) appears among the run's logged overrides. */
static int all_loaded(const char *want, const char *logged)
{
    char w[256], *s = NULL;
    snprintf(w, sizeof(w), "%s", want);
    if (!w[0]) return 0;
    for (char *t = strtok_r(w, " ", &s); t; t = strtok_r(NULL, " ", &s))
        if (!strstr(logged, t)) return 0;
    return 1;
}

static int cmp_d(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

typedef struct {
    int ok;                 /* bench exited 0 and printed passes+1 DEPTHBENCH lines */
    double tok_s[MAXP];     /* timed passes (pass 1, the digest pass, excluded) */
    int ntok;
    double median;
    char digest[24];        /* pass 1 logits_fnv1a */
    char ovr_fnv[24];       /* fnv1a in the FC_PTX_DIR log line, "" if none */
    int ovr_lines;
    char ovr_all[512];      /* every logged override hash, space-separated */
    double t0, t1;
    int no;                 /* run number (0 = not run) */
} run_t;

/* Run the bench once. ptxdir = NULL: embedded PTX (the base arm). */
/* KS_BENCH=<path> among a candidate's env words: that run uses its own bench binary (a
 * variant that changes host launch code). Returns the binary to run. */
static const char *bench_of(const char *envs, char *buf, size_t n)
{
    const char *p = strstr(envs, "KS_BENCH=");
    if (!p) return bench;
    snprintf(buf, n, "%s", p + 9);
    buf[strcspn(buf, " \t")] = 0;
    return buf;
}

static void run_bench(const char *tag, const char *ptxdir, const char *envs, run_t *r)
{
    char outp[700], errp[700], cmd[3000], bbuf[512];
    const char *bin = bench_of(envs, bbuf, sizeof(bbuf));
    memset(r, 0, sizeof(*r));
    r->no = ++run_no;
    snprintf(outp, sizeof(outp), "%s/runs/%03d-%s.out", out_dir, run_no, tag);
    snprintf(errp, sizeof(errp), "%s/runs/%03d-%s.err", out_dir, run_no, tag);
    char ks[64] = "1";
    for (int i = 0; i < passes && strlen(ks) < 60; i++)
        strcat(ks, ",1");
    snprintf(cmd, sizeof(cmd),
             "%s%s %s QWEN35_DEPTH_KS=%s QWEN35_DEPTH_DIGEST=1 QWEN35_DEPTH_DIGEST_PASSES=1 "
             "%s %s 1 %d %d > %s 2> %s",
             ptxdir ? "FC_PTX_DIR=" : "env -u FC_PTX_DIR", ptxdir ? ptxdir : "", envs, ks,
             bin, model, depth, ngen, outp, errp);
    r->t0 = now_s();
    int rc = system(cmd);
    r->t1 = now_s();
    FILE *f = fopen(outp, "r");
    char line[1024];
    int nline = 0;
    while (f && fgets(line, sizeof(line), f)) {
        char *p;
        if (!strncmp(line, "DEPTHBENCH", 10) && (p = strstr(line, "per_user="))) {
            if (nline > 0 && r->ntok < MAXP)
                r->tok_s[r->ntok++] = atof(p + 9);
            nline++;
        } else if (!strncmp(line, "DIGEST", 6) && !r->digest[0] && (p = strstr(line, "logits_fnv1a="))) {
            sscanf(p + 13, "%16s", r->digest);
        }
    }
    if (f) fclose(f);
    f = fopen(errp, "r");
    while (f && fgets(line, sizeof(line), f)) {
        char *p = strstr(line, "FC_PTX_DIR: ");
        if (p && (p = strstr(p, "fnv1a="))) {
            r->ovr_lines++;
            if (strlen(r->ovr_all) < sizeof(r->ovr_all) - 20) {
                char h[24] = "";
                sscanf(p + 6, "%16s", h);
                strcat(r->ovr_all, h);
                strcat(r->ovr_all, " ");
            }
            if (!r->ovr_fnv[0]) sscanf(p + 6, "%16s", r->ovr_fnv);
        }
    }
    if (f) fclose(f);
    r->ok = rc == 0 && r->ntok == passes && r->digest[0];
    if (r->ntok) {
        double s[MAXP];
        memcpy(s, r->tok_s, sizeof(double) * (size_t)r->ntok);
        qsort(s, (size_t)r->ntok, sizeof(double), cmp_d);
        r->median = r->ntok % 2 ? s[r->ntok / 2] : 0.5 * (s[r->ntok / 2 - 1] + s[r->ntok / 2]);
    }
}

static void ledger_row(const char *kind, const cand_t *c, const run_t *r, const char *gate,
                       double base_ref, const char *kg)
{
    char toks[256] = "";
    for (int i = 0; i < r->ntok; i++) {
        char b[24];
        snprintf(b, sizeof(b), "%s%.2f", i ? "," : "", r->tok_s[i]);
        strcat(toks, b);
    }
    fprintf(ledger, "%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%.3f\t%s\t%.3f\t%.4f\t%.0f\t%.0f\n", r->no,
            kind, c ? c->name : "base", c ? c->module : "-", c ? c->diff : "-",
            r->ovr_fnv[0] ? r->ovr_fnv : "-", r->digest[0] ? r->digest : "-", gate, r->median,
            toks, base_ref, base_ref > 0 && r->median > 0 ? r->median / base_ref : 0.0, r->t0,
            r->t1);
    (void)kg;
    fflush(ledger);
}

/* Kernel rung: `<kgate> <file>` under the given PTX dir; returns the printed digest or "". */
static void run_kgate(const char *tag, const char *ptxdir, const char *envs, char *dg)
{
    char outp[700], cmd[2400], line[512];
    dg[0] = 0;
    if (!kgate[0]) return;
    snprintf(outp, sizeof(outp), "%s/runs/kgate-%s.out", out_dir, tag);
    snprintf(cmd, sizeof(cmd), "%s%s %s %s %s/runs/kgate-%s.bin > %s 2>&1",
             ptxdir ? "FC_PTX_DIR=" : "env -u FC_PTX_DIR", ptxdir ? ptxdir : "", envs, kgate, out_dir,
             tag, outp);
    if (system(cmd) != 0) return;
    FILE *f = fopen(outp, "r");
    while (f && fgets(line, sizeof(line), f)) {
        char *p = strstr(line, "KGATE digest=");
        if (p) sscanf(p + 13, "%16s", dg);
    }
    if (f) fclose(f);
}

static int parse_plan(const char *path)
{
    FILE *f = fopen(path, "r");
    char line[2048];
    if (!f) { perror(path); return -1; }
    while (fgets(line, sizeof(line), f)) {
        char k[32], v[1024];
        line[strcspn(line, "\n")] = 0;
        if (!line[0] || line[0] == '#') continue;
        if (sscanf(line, "set %31s %1023[^\n]", k, v) == 2) {
            if (!strcmp(k, "bench")) snprintf(bench, sizeof(bench), "%s", v);
            else if (!strcmp(k, "model")) snprintf(model, sizeof(model), "%s", v);
            else if (!strcmp(k, "base_ptx")) snprintf(base_ptx, sizeof(base_ptx), "%s", v);
            else if (!strcmp(k, "kgate")) snprintf(kgate, sizeof(kgate), "%s", v);
            else if (!strcmp(k, "depth")) depth = atoi(v);
            else if (!strcmp(k, "ngen")) ngen = atoi(v);
            else if (!strcmp(k, "passes")) passes = atoi(v);
            else if (!strcmp(k, "base_every")) base_every = atoi(v);
            else { fprintf(stderr, "plan: unknown set %s\n", k); return -1; }
        } else if (!strncmp(line, "cand ", 5) && ncand < MAXC) {
            cand_t *c = &cand[ncand];
            int used = 0;
            if (sscanf(line + 5, "%63s %127s %1023s %23s %n", c->name, c->module, c->ptx, c->diff,
                       &used) < 4) {
                fprintf(stderr, "plan: bad cand line: %s\n", line);
                return -1;
            }
            snprintf(c->env, sizeof(c->env), "%s", used ? line + 5 + used : "");
            ncand++;
        } else {
            fprintf(stderr, "plan: bad line: %s\n", line);
            return -1;
        }
    }
    fclose(f);
    if (passes < 1 || passes >= MAXP) passes = 3;
    if (base_every < 1) base_every = 1;
    return bench[0] && model[0] && base_ptx[0] ? 0 : -1;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: ks_eval <plan> <out dir>\n"); return 2; }
    snprintf(out_dir, sizeof(out_dir), "%s", argv[2]);
    if (parse_plan(argv[1])) { fprintf(stderr, "plan: needs bench, model, base_ptx\n"); return 2; }
    char p[700];
    snprintf(p, sizeof(p), "%s/runs", out_dir);
    mkdir(out_dir, 0755);
    mkdir(p, 0755);
    snprintf(p, sizeof(p), "%s/ledger.tsv", out_dir);
    ledger = fopen(p, "a");
    if (!ledger) { perror(p); return 1; }
    fprintf(ledger, "#run\tkind\tname\tmodule\tdiff\tptx_fnv\tdigest\tgate\ttok_s_median\ttok_s_passes"
                    "\tbase_ref\tratio\tt0\tt1\n");
    printf("@assay config depth=%d ngen=%d passes=%d base_every=%d candidates=%d\n", depth, ngen,
           passes, base_every, ncand);

    char base_kg[24] = "";
    run_kgate("base", NULL, "", base_kg);
    if (kgate[0] && !base_kg[0]) { fprintf(stderr, "kgate: base run printed no digest\n"); return 1; }

    run_t base_prev, cur;
    run_bench("base", NULL, "", &base_prev);
    ledger_row("base", NULL, &base_prev, base_prev.ok ? "base" : "BASE_FAIL", 0, "");
    if (!base_prev.ok) { fprintf(stderr, "base run failed\n"); return 1; }
    char base_digest[24];
    snprintf(base_digest, sizeof(base_digest), "%s", base_prev.digest);
    int base_disagree = 0;
    printf("@assay metric step=0 base_tok_s=%.3f\n", base_prev.median);

    /* Candidates are scored in groups of base_every between two base runs. */
    for (int g = 0; g < ncand; g += base_every) {
        run_t res[MAXC];
        char gate[MAXC][32];
        int n = ncand - g < base_every ? ncand - g : base_every;
        for (int i = 0; i < n; i++) {
            cand_t *c = &cand[g + i];
            char dir[700], dst[800], base_mod[700], cmd[2000], want[256] = "";
            long bytes = 0;
            int env_only = c->module[0] == '-';
            memset(&res[i], 0, sizeof(res[i]));
            if (env_only && !c->env[0]) {
                snprintf(gate[i], sizeof(gate[i]), "G0_NOCHANGE");
                continue;
            }
            if (strstr(c->env, "KS_BENCH=")) {
                char bb[512];
                int same = same_file(bench_of(c->env, bb, sizeof(bb)), bench);
                if (same != 0) {
                    snprintf(gate[i], sizeof(gate[i]), same > 0 ? "G0_SAME_BENCH" : "G0_NO_BENCH");
                    continue;
                }
            }
            if (!env_only) {
                /* module "a,b" + ptx "pa,pb": every listed module comes from its file. */
                char mods[128], ptxs[1024], *sm = NULL, *sp = NULL;
                snprintf(dir, sizeof(dir), "%s/ptx/%s", out_dir, c->name);
                snprintf(cmd, sizeof(cmd), "rm -rf %s && mkdir -p %s", dir, dir);
                if (system(cmd) != 0) { snprintf(gate[i], sizeof(gate[i]), "G0_DIR"); continue; }
                snprintf(mods, sizeof(mods), "%s", c->module);
                snprintf(ptxs, sizeof(ptxs), "%s", c->ptx);
                char *m = strtok_r(mods, ",", &sm), *px = strtok_r(ptxs, ",", &sp);
                gate[i][0] = 0;
                want[0] = 0;
                for (; m && px; m = strtok_r(NULL, ",", &sm), px = strtok_r(NULL, ",", &sp)) {
                    snprintf(base_mod, sizeof(base_mod), "%s/%s.ptx", base_ptx, m);
                    int same = same_file(px, base_mod);
                    if (same != 0) {
                        snprintf(gate[i], sizeof(gate[i]), same > 0 ? "G0_IDENTICAL" : "G0_MISSING");
                        break;
                    }
                    snprintf(dst, sizeof(dst), "%s/%s.ptx", dir, m);
                    snprintf(cmd, sizeof(cmd), "cp %s %s", px, dst);
                    if (system(cmd) != 0) { snprintf(gate[i], sizeof(gate[i]), "G0_COPY"); break; }
                    char h[24];
                    snprintf(h, sizeof(h), "%016llx ", (unsigned long long)fnv_file(dst, &bytes));
                    if (strlen(want) + strlen(h) < sizeof(want)) strcat(want, h);
                }
                if (gate[i][0]) continue;
            }
            if (kgate[0]) {
                char kg[24];
                run_kgate(c->name, env_only ? NULL : dir, c->env, kg);
                if (strcmp(kg, base_kg)) {
                    snprintf(gate[i], sizeof(gate[i]), kg[0] ? "G2_KERNEL_DIFF" : "G2_KERNEL_FAIL");
                    continue;
                }
            }
            run_bench(c->name, env_only ? NULL : dir, c->env, &res[i]);
            if (!res[i].ok) snprintf(gate[i], sizeof(gate[i]), "RUN_FAIL");
            else if (!env_only && !all_loaded(want, res[i].ovr_all))
                snprintf(gate[i], sizeof(gate[i]), "G1_NOT_LOADED");
            else if (strcmp(res[i].digest, base_digest))
                snprintf(gate[i], sizeof(gate[i]), "G3_DIGEST_DIFF");
            else
                snprintf(gate[i], sizeof(gate[i]), env_only ? "PASS_ENV" : "PASS");
        }
        run_bench("base", NULL, "", &cur);
        if (!cur.ok || strcmp(cur.digest, base_digest)) base_disagree++;
        double ref = 0.5 * (base_prev.median + cur.median);
        for (int i = 0; i < n; i++) {
            cand_t *c = &cand[g + i];
            ledger_row("cand", c, &res[i], gate[i], ref, "");
            int pass = !strncmp(gate[i], "PASS", 4);
            printf("@assay metric step=%d cand_tok_s=%.3f base_ref=%.3f ratio=%.4f gate_pass=%d\n",
                   g + i + 1, res[i].median, ref, ref > 0 && res[i].median > 0 ? res[i].median / ref : 0,
                   pass);
            printf("CAND %-24s %-18s %-16s tok/s %.3f ref %.3f ratio %.4f\n", c->name, c->module,
                   gate[i], res[i].median, ref, ref > 0 && res[i].median > 0 ? res[i].median / ref : 0);
        }
        ledger_row("base", NULL, &cur, cur.ok && !strcmp(cur.digest, base_digest) ? "base" : "BASE_DIFF",
                   0, "");
        printf("@assay metric step=%d base_tok_s=%.3f\n", g + n, cur.median);
        base_prev = cur;
        fflush(stdout);
    }
    printf("BASE runs disagreeing with the first: %d\n", base_disagree);
    printf("@assay done%s\n", base_disagree ? " status=fail reason=base_digest_unstable" : "");
    fclose(ledger);
    return base_disagree ? 1 : 0;
}
