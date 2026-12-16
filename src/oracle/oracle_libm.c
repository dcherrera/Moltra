/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   oracle_libm.c
 * @brief  glibc float libm (generic C, no FMA) ported bit for bit.
 *
 * expf / sinf / cosf / powf: the algorithms and constants of Arm optimized-routines
 * (MIT OR Apache-2.0 WITH LLVM-exception), as glibc ships them in sysdeps/ieee754/flt-32
 * (TOINT_INTRINSICS = 0 on x86-64). log1pf: CORE-MATH by Alexei Sibidanov (MIT), as
 * glibc ships it since 2.41. Errno and FP exception side effects are not reproduced,
 * only the returned values.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "oracle_libm.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__FAST_MATH__)
#error "oracle_libm.c must be built without -ffast-math (see ORACLE_CFLAGS)"
#endif

static uint32_t as_u32(float f) { uint32_t u; memcpy(&u, &f, sizeof(u)); return u; }
static float as_f32(uint32_t u) { float f; memcpy(&f, &u, sizeof(f)); return f; }
static uint64_t as_u64(double d) { uint64_t u; memcpy(&u, &d, sizeof(u)); return u; }
static double as_f64(uint64_t u) { double d; memcpy(&d, &u, sizeof(d)); return d; }

/* glibc's xflowf: the overflow / underflow result is y * y in float. */
static float xflow(uint32_t sign, float y) {
    volatile float v = sign ? -y : y;
    return v * y;
}

/* ---- exp2f data (shared by expf and powf) ---- */

#define EXP2F_BITS 5
#define EXP2F_N (1 << EXP2F_BITS)

static const uint64_t k_exp2f_tab[EXP2F_N] = {
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};
static const double k_exp2f_shift = 0x1.8p+52;
static const double k_exp2f_shift_scaled = 0x1.8p+52 / EXP2F_N;
static const double k_exp2f_poly[3] = {
    0x1.c6af84b912394p-5, 0x1.ebfce50fac4f3p-3, 0x1.62e42ff0c52d6p-1,
};
static const double k_exp2f_invln2_scaled = 0x1.71547652b82fep+0 * EXP2F_N;
static const double k_exp2f_poly_scaled[3] = {
    0x1.c6af84b912394p-5 / EXP2F_N / EXP2F_N / EXP2F_N,
    0x1.ebfce50fac4f3p-3 / EXP2F_N / EXP2F_N,
    0x1.62e42ff0c52d6p-1 / EXP2F_N,
};

static uint32_t top12(float x) { return as_u32(x) >> 20; }

float pn_oracle_expf(float x) {
    const double xd = x;
    const uint32_t abstop = top12(x) & 0x7ff;
    if (abstop >= top12(88.0f)) {
        if (as_u32(x) == as_u32(-INFINITY))
            return 0.0f;
        if (abstop >= top12(INFINITY))
            return x + x;
        if (x > 0x1.62e42ep6f)
            return xflow(0, 0x1p97f);
        if (x < -0x1.9fe368p6f)
            return xflow(0, 0x1p-95f);
        if (x < -0x1.9d1d9ep6f)
            return xflow(0, 0x1.4p-75f);
    }
    double z = k_exp2f_invln2_scaled * xd;
    double kd = z + k_exp2f_shift;
    const uint64_t ki = as_u64(kd);
    kd -= k_exp2f_shift;
    const double r = z - kd;
    uint64_t t = k_exp2f_tab[ki % EXP2F_N];
    t += ki << (52 - EXP2F_BITS);
    const double s = as_f64(t);
    z = k_exp2f_poly_scaled[0] * r + k_exp2f_poly_scaled[1];
    const double r2 = r * r;
    double y = k_exp2f_poly_scaled[2] * r + 1;
    y = z * r2 + y;
    y = y * s;
    return (float)y;
}

/* ---- sinf / cosf ---- */

typedef struct {
    double sign[4];
    double hpi_inv;     /* 2/pi * 2^24 */
    double hpi;
    double c0, c1, c2, c3, c4;
    double s1, s2, s3;
} sincos_poly;

static const sincos_poly k_sincos[2] = {
    { { 1.0, -1.0, -1.0, 1.0 }, 0x1.45F306DC9C883p+23, 0x1.921FB54442D18p0, 0x1p0,
      -0x1.ffffffd0c621cp-2, 0x1.55553e1068f19p-5, -0x1.6c087e89a359dp-10, 0x1.99343027bf8c3p-16,
      -0x1.555545995a603p-3, 0x1.1107605230bc4p-7, -0x1.994eb3774cf24p-13 },
    { { 1.0, -1.0, -1.0, 1.0 }, 0x1.45F306DC9C883p+23, 0x1.921FB54442D18p0, -0x1p0,
      0x1.ffffffd0c621cp-2, -0x1.55553e1068f19p-5, 0x1.6c087e89a359dp-10, -0x1.99343027bf8c3p-16,
      -0x1.555545995a603p-3, 0x1.1107605230bc4p-7, -0x1.994eb3774cf24p-13 },
};

static const uint32_t k_inv_pio4[24] = {
    0xa2,       0xa2f9,     0xa2f983,   0xa2f9836e, 0xf9836e4e, 0x836e4e44,
    0x6e4e4415, 0x4e441529, 0x441529fc, 0x1529fc27, 0x29fc2757, 0xfc2757d1,
    0x2757d1f5, 0x57d1f534, 0xd1f534dd, 0xf534ddc0, 0x34ddc0db, 0xddc0db62,
    0xc0db6295, 0xdb629599, 0x6295993c, 0x95993c43, 0x993c4390, 0x3c439041,
};

static const double k_pi63 = 0x1.921FB54442D18p-62;
static const float k_pio4 = 0x1.921FB6p-1f;

static uint32_t abstop12(float x) { return (as_u32(x) >> 20) & 0x7ff; }

static double reduce_fast(double x, const sincos_poly *p, int *np) {
    const double r = x * p->hpi_inv;
    const int n = ((int32_t)r + 0x800000) >> 24;
    *np = n;
    return x - n * p->hpi;
}

static double reduce_large(uint32_t xi, int *np) {
    const uint32_t *arr = &k_inv_pio4[(xi >> 26) & 15];
    const int shift = (xi >> 23) & 7;
    xi = (xi & 0xffffff) | 0x800000;
    xi <<= shift;
    uint64_t res0 = xi * arr[0];
    const uint64_t res1 = (uint64_t)xi * arr[4];
    const uint64_t res2 = (uint64_t)xi * arr[8];
    res0 = (res2 >> 32) | (res0 << 32);
    res0 += res1;
    const uint64_t n = (res0 + (1ULL << 61)) >> 62;
    res0 -= n << 62;
    const double x = (double)(int64_t)res0;
    *np = (int)n;
    return x * k_pi63;
}

static float sinf_poly(double x, double x2, const sincos_poly *p, int n) {
    if ((n & 1) == 0) {
        const double x3 = x * x2;
        const double s1 = p->s2 + x2 * p->s3;
        const double x7 = x3 * x2;
        const double s = x + x3 * p->s1;
        return (float)(s + x7 * s1);
    }
    const double x4 = x2 * x2;
    const double c2 = p->c3 + x2 * p->c4;
    const double c1 = p->c0 + x2 * p->c1;
    const double x6 = x4 * x2;
    const double c = c1 + x4 * p->c2;
    return (float)(c + x6 * c2);
}

/* cos = 1: the cosine of a reduced argument is the sine polynomial one quadrant on. */
static float sincosf_eval(float y, int cos) {
    double x = y;
    int n = 0;
    const sincos_poly *p = &k_sincos[0];
    if (abstop12(y) < abstop12(k_pio4)) {
        const double x2 = x * x;
        if (abstop12(y) < abstop12(0x1p-12f))
            return cos ? 1.0f : y;
        return sinf_poly(x, x2, p, cos);
    }
    if (abstop12(y) < abstop12(120.0f)) {
        x = reduce_fast(x, p, &n);
        const double s = p->sign[n & 3];
        if (n & 2)
            p = &k_sincos[1];
        return sinf_poly(x * s, x * x, p, cos ? n ^ 1 : n);
    }
    if (abstop12(y) < abstop12(INFINITY)) {
        const uint32_t xi = as_u32(y);
        const int sign = (int)(xi >> 31);
        x = reduce_large(xi, &n);
        const double s = p->sign[(n + sign) & 3];
        if ((n + sign) & 2)
            p = &k_sincos[1];
        return sinf_poly(x * s, x * x, p, cos ? n ^ 1 : n);
    }
    return (y - y) / (y - y);
}

float pn_oracle_sinf(float x) { return sincosf_eval(x, 0); }

float pn_oracle_cosf(float x) { return sincosf_eval(x, 1); }

/* ---- powf ---- */

#define POWF_LOG2_N 16
#define POWF_OFF 0x3f330000

static const double k_powf_log2_tab[POWF_LOG2_N][2] = {
    { 0x1.661ec79f8f3bep+0, -0x1.efec65b963019p-2 },
    { 0x1.571ed4aaf883dp+0, -0x1.b0b6832d4fca4p-2 },
    { 0x1.49539f0f010bp+0, -0x1.7418b0a1fb77bp-2 },
    { 0x1.3c995b0b80385p+0, -0x1.39de91a6dcf7bp-2 },
    { 0x1.30d190c8864a5p+0, -0x1.01d9bf3f2b631p-2 },
    { 0x1.25e227b0b8eap+0, -0x1.97c1d1b3b7afp-3 },
    { 0x1.1bb4a4a1a343fp+0, -0x1.2f9e393af3c9fp-3 },
    { 0x1.12358f08ae5bap+0, -0x1.960cbbf788d5cp-4 },
    { 0x1.0953f419900a7p+0, -0x1.a6f9db6475fcep-5 }, { 0x1p+0, 0x0p+0 },
    { 0x1.e608cfd9a47acp-1, 0x1.338ca9f24f53dp-4 },  { 0x1.ca4b31f026aap-1, 0x1.476a9543891bap-3 },
    { 0x1.b2036576afce6p-1, 0x1.e840b4ac4e4d2p-3 },  { 0x1.9c2d163a1aa2dp-1, 0x1.40645f0c6651cp-2 },
    { 0x1.886e6037841edp-1, 0x1.88e9c2c1b9ff8p-2 },  { 0x1.767dcf5534862p-1, 0x1.ce0a44eb17bccp-2 },
};
static const double k_powf_log2_poly[5] = {
    0x1.27616c9496e0bp-2, -0x1.71969a075c67ap-2, 0x1.ec70a6ca7baddp-2, -0x1.7154748bef6c8p-1,
    0x1.71547652ab82bp0,
};

static double powf_log2(uint32_t ix) {
    const uint32_t tmp = ix - POWF_OFF;
    const int i = (int)((tmp >> (23 - 4)) % POWF_LOG2_N);
    const uint32_t top = tmp & 0xff800000;
    const uint32_t iz = ix - top;
    const int k = (int32_t)top >> 23;
    const double invc = k_powf_log2_tab[i][0], logc = k_powf_log2_tab[i][1];
    const double z = as_f32(iz);
    const double *A = k_powf_log2_poly;
    const double r = z * invc - 1;
    const double y0 = logc + (double)k;
    const double r2 = r * r;
    double y = A[0] * r + A[1];
    const double p = A[2] * r + A[3];
    const double r4 = r2 * r2;
    double q = A[4] * r + y0;
    q = p * r2 + q;
    y = y * r4 + q;
    return y;
}

static double powf_exp2(double xd, uint32_t sign_bias) {
    double kd = xd + k_exp2f_shift_scaled;
    const uint64_t ki = as_u64(kd);
    kd -= k_exp2f_shift_scaled;
    const double r = xd - kd;
    uint64_t t = k_exp2f_tab[ki % EXP2F_N];
    const uint64_t ski = ki + sign_bias;
    t += ski << (52 - EXP2F_BITS);
    const double s = as_f64(t);
    const double z = k_exp2f_poly[0] * r + k_exp2f_poly[1];
    const double r2 = r * r;
    double y = k_exp2f_poly[2] * r + 1;
    y = z * r2 + y;
    return y * s;
}

static int powf_checkint(uint32_t iy) {
    const int e = iy >> 23 & 0xff;
    if (e < 0x7f)
        return 0;
    if (e > 0x7f + 23)
        return 2;
    if (iy & ((1u << (0x7f + 23 - e)) - 1))
        return 0;
    if (iy & (1u << (0x7f + 23 - e)))
        return 1;
    return 2;
}

static int zeroinfnan(uint32_t ix) { return 2 * ix - 1 >= 2u * 0x7f800000 - 1; }

/* Either x is zero / subnormal / inf / nan or y is zero / inf / nan: glibc's slow path. */
static int powf_special(float x, float y, uint32_t *pix, uint32_t *sign_bias, float *out) {
    uint32_t ix = *pix;
    const uint32_t iy = as_u32(y);
    if (zeroinfnan(iy)) {
        if (2 * iy == 0)
            *out = 1.0f;
        else if (ix == 0x3f800000)
            *out = 1.0f;
        else if (2 * ix > 2u * 0x7f800000 || 2 * iy > 2u * 0x7f800000)
            *out = x + y;
        else if (2 * ix == 2 * 0x3f800000)
            *out = 1.0f;
        else if ((2 * ix < 2 * 0x3f800000) == !(iy & 0x80000000))
            *out = 0.0f;
        else
            *out = y * y;
        return 1;
    }
    if (zeroinfnan(ix)) {
        float x2 = x * x;
        if (ix & 0x80000000 && powf_checkint(iy) == 1)
            x2 = -x2;
        *out = iy & 0x80000000 ? 1 / x2 : x2;
        return 1;
    }
    if (ix & 0x80000000) {
        const int yint = powf_checkint(iy);
        if (yint == 0) {
            *out = (x - x) / (x - x);
            return 1;
        }
        if (yint == 1)
            *sign_bias = 1u << (EXP2F_BITS + 11);
        ix &= 0x7fffffff;
    }
    if (ix < 0x00800000) {
        ix = as_u32(x * 0x1p23f);
        ix &= 0x7fffffff;
        ix -= 23 << 23;
    }
    *pix = ix;
    return 0;
}

float pn_oracle_powf(float x, float y) {
    uint32_t sign_bias = 0;
    uint32_t ix = as_u32(x);
    float out = 0.0f;
    if ((ix - 0x00800000 >= 0x7f800000 - 0x00800000 || zeroinfnan(as_u32(y))) &&
        powf_special(x, y, &ix, &sign_bias, &out))
        return out;
    const double ylogx = (double)y * powf_log2(ix);
    if ((as_u64(ylogx) >> 47 & 0xffff) >= as_u64(126.0) >> 47) {
        if (ylogx <= -150.0)
            return xflow(sign_bias, 0x1p-95f);
        if (ylogx < -149.0)
            return xflow(sign_bias, 0x1.4p-75f);
        if (ylogx > 0x1.fffffffa3aae2p+6) {
            if (ylogx > 0x1.fffffffd1d571p+6)
                return xflow(sign_bias, 0x1p97f);
            return sign_bias ? -0x1.fffffep127f : 0x1.fffffep127f;
        }
    }
    return (float)powf_exp2(ylogx, sign_bias);
}

/* ---- log1pf (CORE-MATH) ---- */

static const double k_l1p_x0[32] = {
    0x1.f81f82p-1,  0x1.e9131acp-1, 0x1.dae6077p-1, 0x1.cd85689p-1, 0x1.c0e0704p-1, 0x1.b4e81b5p-1,
    0x1.a98ef6p-1,  0x1.9ec8e95p-1, 0x1.948b0fdp-1, 0x1.8acb90fp-1, 0x1.8181818p-1, 0x1.78a4c81p-1,
    0x1.702e05cp-1, 0x1.6816817p-1, 0x1.605816p-1,  0x1.58ed231p-1, 0x1.51d07ebp-1, 0x1.4afd6ap-1,
    0x1.446f865p-1, 0x1.3e22cbdp-1, 0x1.3813814p-1, 0x1.323e34ap-1, 0x1.2c9fb4ep-1, 0x1.27350b9p-1,
    0x1.21fb781p-1, 0x1.1cf06aep-1, 0x1.1811812p-1, 0x1.135c811p-1, 0x1.0ecf56cp-1, 0x1.0a6810ap-1,
    0x1.0624dd3p-1, 0x1.0204081p-1,
};
static const double k_l1p_lixb[32] = {
    0x1.fc0a8909b4218p-7, 0x1.77458f51aac89p-5, 0x1.341d793afb997p-4, 0x1.a926d3a5ebd2ap-4,
    0x1.0d77e7a8a823dp-3, 0x1.44d2b6c557102p-3, 0x1.7ab89040accecp-3, 0x1.af3c94ecab3d6p-3,
    0x1.e27076d54e6c9p-3, 0x1.0a324e3888ad5p-2, 0x1.22941fc0c7357p-2, 0x1.3a64c56ae3fdbp-2,
    0x1.51aad874af21fp-2, 0x1.686c81d300eap-2,  0x1.7eaf83c7fa9b5p-2, 0x1.947941aa610ecp-2,
    0x1.a9cec9a3f023bp-2, 0x1.beb4d9ea4156ep-2, 0x1.d32fe7f35e5c7p-2, 0x1.e7442617b817ap-2,
    0x1.faf588dd5ed1p-2,  0x1.0723e5c635c39p-1, 0x1.109f39d53c99p-1,  0x1.19ee6b38a4668p-1,
    0x1.23130d7f93c3bp-1, 0x1.2c0e9ec9b0b85p-1, 0x1.34e289cb35eccp-1, 0x1.3d9026ad3d3f3p-1,
    0x1.4618bc1eadbbbp-1, 0x1.4e7d8127dd8a9p-1, 0x1.56bf9d5967092p-1, 0x1.5ee02a926936ep-1,
};
static const double k_l1p_lix[32] = {
    0x1.fc0a890fc03e4p-7, 0x1.77458f532dcfcp-5, 0x1.341d793bbd1d1p-4, 0x1.a926d3a6ad563p-4,
    0x1.0d77e7a908e59p-3, 0x1.44d2b6c5b7d1ep-3, 0x1.7ab890410d909p-3, 0x1.af3c94ed0bff3p-3,
    0x1.e27076d5af2e6p-3, 0x1.0a324e38b90e3p-2, 0x1.22941fc0f7966p-2, 0x1.3a64c56b145eap-2,
    0x1.51aad874df82dp-2, 0x1.686c81d3314afp-2, 0x1.7eaf83c82afc3p-2, 0x1.947941aa916fbp-2,
    0x1.a9cec9a42084ap-2, 0x1.beb4d9ea71b7cp-2, 0x1.d32fe7f38ebd5p-2, 0x1.e7442617e8788p-2,
    0x1.faf588dd8f31fp-2, 0x1.0723e5c64df4p-1,  0x1.109f39d554c97p-1, 0x1.19ee6b38bc96fp-1,
    0x1.23130d7fabf43p-1, 0x1.2c0e9ec9c8e8cp-1, 0x1.34e289cb4e1d3p-1, 0x1.3d9026ad556fbp-1,
    0x1.4618bc1ec5ec2p-1, 0x1.4e7d8127f5bb1p-1, 0x1.56bf9d597f399p-1, 0x1.5ee02a9281675p-1,
};
static const double k_l1p_b[8] = {
    0x1p+0, -0x1p-1, 0x1.5555555556f6bp-2, -0x1.00000000029b9p-2, 0x1.9999988d176e4p-3,
    -0x1.55555418889a7p-3, 0x1.24adeca50e2bcp-3, -0x1.001ba33bf57cfp-3,
};
static const double k_l1p_c[5] = {
    -0x1.3902c33434e7fp-43, 0x1.ffffffe1cbed5p-1, -0x1.ffffff7d1b014p-2, 0x1.5564e0ed3613ap-2,
    -0x1.0012232a00d4ap-2,
};

static float log1pf_small(float x) {
    const double *b = k_l1p_b;
    const double z = x;
    const double z2 = z * z, z4 = z2 * z2;
    const double f = z2 * ((b[1] + z * b[2]) + z2 * (b[3] + z * b[4]) +
                           z4 * ((b[5] + z * b[6]) + z2 * b[7]));
    double r = z + f;
    if ((as_u64(r) & 0xfffffffll) == 0)
        r += 0x1p14 * (f + (z - r));
    return (float)r;
}

/* The rare hard cases where the fast evaluation cannot decide the rounding. */
static float log1pf_slow(float x, double z, double z2, int e, unsigned j) {
    const double *b = k_l1p_b;
    const double z4 = z2 * z2;
    const double f = z * ((b[0] + z * b[1]) + z2 * (b[2] + z * b[3]) +
                          z4 * ((b[4] + z * b[5]) + z2 * (b[6] + z * b[7])));
    const double ln2l = 0x1.7f7d1cf79abcap-20, ln2h = 0x1.62e4p-1;
    const double Lh = ln2h * e, Ll = ln2l * e;
    const double rl = f + Ll + k_l1p_lix[j];
    double tr = rl + Lh;
    if ((as_u64(tr) & 0xfffffffll) == 0) {
        if (x == -0x1.247ab0p-6f)
            return -0x1.271f0ep-6f - 0x1p-31f;
        if (x == -0x1.3a415ep-5f)
            return -0x1.407112p-5f + 0x1p-30f;
        if (x == 0x1.fb035ap-2f)
            return 0x1.9bddc2p-2f + 0x1p-27f;
        tr += 64 * (rl + (Lh - tr));
    } else if (rl + (Lh - tr) == 0.0) {
        if (x == 0x1.b7fd86p-4f)
            return 0x1.a1ece2p-4f + 0x1p-29f;
        if (x == -0x1.3a415ep-5f)
            return -0x1.407112p-5f + 0x1p-30f;
        if (x == 0x1.43c7e2p-6f)
            return 0x1.409f80p-6f + 0x1p-31f;
    }
    return (float)tr;
}

float pn_oracle_log1pf(float x) {
    const uint32_t ux = as_u32(x);
    const uint32_t ax = ux & (~0u >> 1);
    if (ax < 0x3c880000) {
        if (ax < 0x33000000)
            return ax ? fmaf(x, -x, x) : x;
        return log1pf_small(x);
    }
    if (ux >= 0xbf800000u || ax >= 0x7f800000) {
        if (ux == 0xbf800000u)
            return -INFINITY;
        if (ux == 0x7f800000u)
            return x;
        if ((ux << 1) > 0xff000000u)
            return x + x;
        return NAN;
    }
    const uint64_t tp = as_u64((double)x + 1);
    int e = (int)(tp >> 52);
    const uint64_t m52 = tp & (~(uint64_t)0 >> 12);
    const unsigned j = (unsigned)(tp >> (52 - 5)) & 31;
    e -= 0x3ff;
    const double xd = as_f64(m52 | ((uint64_t)0x3ff << 52));
    const double z = xd * k_l1p_x0[j] - 1;
    const double *c = k_l1p_c;
    const double ln2 = 0x1.62e42fefa39efp-1;
    const double z2 = z * z;
    const double r = (ln2 * e + k_l1p_lixb[j]) + z * ((c[1] + z * c[2]) + z2 * (c[3] + z * c[4]));
    const float ub = (float)r;
    const float lb = (float)(r + 2.2e-11);
    if (ub != lb)
        return log1pf_slow(x, z, z2, e, j);
    return ub;
}
