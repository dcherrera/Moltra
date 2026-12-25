/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_local_desktop_fit.c
 * @brief  Desktop mode's memory rules, without a model: the host CPU becomes one "mac-cpu" unit holding the
 *         budget, its free memory the budget left after loaded models and never more than the machine has free;
 *         a load whose need does not fit is refused in plain words before anything loads; the profile's need is
 *         never taken as less than its weights file; the mac-cpu unit takes several models (any other unit one);
 *         a cancel with no load running is refused.
 *
 * @status Done.
 * @issues None
 * @todo   None
 */
#include "local_test_support.h"

#include "../src/local/local_load.h"
#include "../src/local/local_routes.h"
#include "../src/local/unit_place.h"

#define GB(n) ((uint64_t)((n) * 1e9))
#define DIR "build/test_local/desktop_fit"

static void cpu_report(pn_hw_report *hw, uint64_t total, uint64_t free_)
{
    memset(hw, 0, sizeof(*hw));
    hw->n_cards = 1;
    hw->n_units = 1;
    snprintf(hw->cards[0].type, sizeof(hw->cards[0].type), "cpu");
    snprintf(hw->units[0].type, sizeof(hw->units[0].type), "cpu");
    hw->units[0].card = 0;
    hw->units[0].mem_total = total;
    hw->units[0].mem_free = free_;
}

static void test_units(void)
{
    pn_local_ctx ctx;
    pn_host_info host;
    pn_hw_report hw;

    memset(&ctx, 0, sizeof(ctx));
    memset(&host, 0, sizeof(host));
    ctx.desktop = 1;
    ctx.mem_budget = GB(16);
    snprintf(ctx.unit_type, sizeof(ctx.unit_type), "mac-cpu");
    host.ram_total = GB(24);
    host.ram_free = GB(6);
    cpu_report(&hw, GB(24), GB(20));   /* 4 GB held by loaded models */
    pn_local_desktop_units(&ctx, &host, &hw);
    CHECK(strcmp(hw.units[0].type, "mac-cpu") == 0 && strcmp(hw.cards[0].type, "mac-cpu") == 0,
          "the host CPU is one mac-cpu unit");
    CHECK(hw.units[0].mem_total == GB(16), "it holds the budget");
    CHECK(hw.units[0].mem_free == GB(6), "free = the machine's free memory when that is less than the budget left");
    host.ram_free = GB(30);
    cpu_report(&hw, GB(24), GB(20));
    pn_local_desktop_units(&ctx, &host, &hw);
    CHECK(hw.units[0].mem_free == GB(12), "free = the budget left after loaded models (16 - 4)");
    ctx.mem_budget = 0;
    cpu_report(&hw, GB(24), GB(24));
    pn_local_desktop_units(&ctx, &host, &hw);
    CHECK(hw.units[0].mem_total == GB(24), "no budget: the machine's RAM");
}

static void test_fits(void)
{
    pn_cat_profile p;
    pn_loaded_entry e;
    pn_hw_report hw;
    char why[200];

    memset(&p, 0, sizeof(p));
    memset(&e, 0, sizeof(e));
    snprintf(p.hardware.unit_type, sizeof(p.hardware.unit_type), "mac-cpu");
    p.options.present = true;
    p.options.mem_fixed = GB(6.1);
    e.ctx_cap = 4096;
    e.max_sessions = 1;
    cpu_report(&hw, GB(16), GB(3.2));
    snprintf(hw.units[0].type, sizeof(hw.units[0].type), "mac-cpu");
    CHECK(pn_local_desktop_fits(&p, &e, &hw, why, sizeof(why)) != 0 &&
          strcmp(why, "needs 6.1 GB, the Mac has 3.2 GB free") == 0, "refused in plain words");
    hw.units[0].mem_free = GB(8);
    CHECK(pn_local_desktop_fits(&p, &e, &hw, why, sizeof(why)) == 0, "fits with 8 GB free");

    /* A weights file bigger than the profile says: the file is the floor. */
    lt_clean_dir(DIR);
    lt_make_dir(DIR);
    snprintf(e.path, sizeof(e.path), DIR "/w.gguf");
    FILE *f = fopen(e.path, "wb");
    if (f) {
        fseek(f, (long)GB(9) - 1, SEEK_SET);   /* sparse: 9 GB on paper */
        fputc(0, f);
        fclose(f);
    }
    CHECK(pn_local_desktop_fits(&p, &e, &hw, why, sizeof(why)) != 0 && strstr(why, "needs 9.0 GB"),
          "never less than the weights file");
    unlink(e.path);
    snprintf(p.hardware.unit_type, sizeof(p.hardware.unit_type), "k80-gpu");
    CHECK(pn_local_desktop_fits(&p, &e, &hw, why, sizeof(why)) != 0 && strstr(why, "no k80-gpu unit"),
          "a unit type the box lacks");
}

/* The mac-cpu unit is shared: a load may take it with models already on it; any other unit takes one model. */
static void test_shared_unit(void)
{
    pn_hw_unit u;

    memset(&u, 0, sizeof(u));
    u.n_models = 1;
    snprintf(u.type, sizeof(u.type), "mac-cpu");
    CHECK(pn_hw_unit_available(&u), "mac-cpu with a model on it still takes a load");
    u.in_use_other = true;
    CHECK(!pn_hw_unit_available(&u), "not when another program holds it");
    u.in_use_other = false;
    snprintf(u.type, sizeof(u.type), "cpu");
    CHECK(!pn_hw_unit_available(&u), "a cpu unit with a model on it is taken");
    snprintf(u.type, sizeof(u.type), "k80-gpu");
    CHECK(!pn_hw_unit_available(&u), "a die with a model on it is taken");

    /* Placement on an open mac-cpu unit short of memory names the memory, not a busy unit. */
    pn_hw_report hw;
    pn_unit_request rq;
    int units[4], n = 0;
    char why[160];
    cpu_report(&hw, GB(16), GB(3.2));
    snprintf(hw.units[0].type, sizeof(hw.units[0].type), "mac-cpu");
    memset(&rq, 0, sizeof(rq));
    snprintf(rq.unit_type, sizeof(rq.unit_type), "mac-cpu");
    rq.count = 1;
    rq.min_mem_per_unit = GB(6.1);
    CHECK(pn_unit_place(&hw, &rq, units, &n, why, sizeof(why)) != 0 &&
          strcmp(why, "needs 6.1 GB, the Mac has 3.2 GB free") == 0, why);
}

static void test_cancel_idle(void)
{
    char err[160];
    CHECK(pn_local_load_cancel("qwen3-asr-1.7b", err, sizeof(err)) != 0 &&
          strcmp(err, "no load of qwen3-asr-1.7b is running") == 0, "no load running: refused");
}

int main(void)
{
    test_units();
    test_fits();
    test_shared_unit();
    test_cancel_idle();
    return lt_report("test_local_desktop_fit");
}
