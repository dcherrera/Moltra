/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   text_norm_words.c
 * @brief  Word-level normalisation rules: abbreviations and titles, dotted acronyms, month
 *         dates, roman numerals after names and section words, and units after numbers.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "text_norm_internal.h"

#include <ctype.h>
#include <string.h>
#include <strings.h>

#include "text_num.h"

#define TN_WORD_MAX 64

static const char *MONTHS[12] = {
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December",
};

const char *tn_month_name(int month)
{
    return month >= 1 && month <= 12 ? MONTHS[month - 1] : "";
}

/* ---- units --------------------------------------------------------------------------------- */

size_t tn_say_unit(pn_text_buf *b, const tn_number *n, const char *s)
{
    static const struct { const char *sym, *one, *many; } units[] = {
        { "km/h", "kilometer per hour", "kilometers per hour" }, { "mph", "mile per hour", "miles per hour" },
        { "kph", "kilometer per hour", "kilometers per hour" }, { "km", "kilometer", "kilometers" },
        { "cm", "centimeter", "centimeters" }, { "mm", "millimeter", "millimeters" },
        { "kg", "kilogram", "kilograms" }, { "mg", "milligram", "milligrams" },
        { "lbs", "pound", "pounds" }, { "lb", "pound", "pounds" }, { "oz", "ounce", "ounces" },
        { "ft", "foot", "feet" }, { "mi", "mile", "miles" }, { "ml", "milliliter", "milliliters" },
        { "mL", "milliliter", "milliliters" }, { "kWh", "kilowatt hour", "kilowatt hours" },
        { "kW", "kilowatt", "kilowatts" }, { "kHz", "kilohertz", "kilohertz" },
        { "MHz", "megahertz", "megahertz" }, { "GHz", "gigahertz", "gigahertz" },
        { "Hz", "hertz", "hertz" }, { "KB", "kilobyte", "kilobytes" }, { "MB", "megabyte", "megabytes" },
        { "GB", "gigabyte", "gigabytes" }, { "TB", "terabyte", "terabytes" },
        { "ms", "millisecond", "milliseconds" },
    };

    for (size_t i = 0; i < sizeof(units) / sizeof(units[0]); i++) {
        size_t len = strlen(units[i].sym);

        if (strncmp(s, units[i].sym, len) == 0 && !isalnum((unsigned char)s[len])) {
            tn_say_number(b, n);
            pn_tb_word(b, (n->int_value == 1 && !n->frac) ? units[i].one : units[i].many);
            return len;
        }
    }
    return 0;
}

/* ---- helpers ------------------------------------------------------------------------------- */

/* The previous word before p (letters only), copied into out; returns its length. */
static size_t previous_word(const char *text, const char *p, char *out)
{
    const char *e = p, *s;
    size_t n;

    while (e > text && (e[-1] == ' ' || e[-1] == ','))
        e--;
    s = e;
    while (s > text && isalpha((unsigned char)s[-1]))
        s--;
    n = (size_t)(e - s) < TN_WORD_MAX - 1 ? (size_t)(e - s) : TN_WORD_MAX - 1;
    memcpy(out, s, n);
    out[n] = 0;
    return n;
}

/* Next non-space character after q is an uppercase letter (or a quote then one). */
static int next_is_capital(const char *q)
{
    while (*q == ' ')
        q++;
    if (*q == '"' || *q == '\'')
        q++;
    return isupper((unsigned char)*q);
}

static int at_text_end(const char *q)
{
    while (*q == ' ' || *q == '\n' || *q == '\r' || *q == '\t')
        q++;
    return *q == 0;
}

static int roman_value(const char *w, size_t n)
{
    static const char *forms[] = { "", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX" };
    static const char *tens[] = { "", "X", "XX", "XXX" };

    for (int t = 0; t < 4; t++) {
        size_t tl = strlen(tens[t]);
        for (int o = 0; o < 10; o++) {
            size_t ol = strlen(forms[o]);
            if (tl + ol == n && n > 0 && strncmp(w, tens[t], tl) == 0 && strncmp(w + tl, forms[o], ol) == 0)
                return t * 10 + o;
        }
    }
    return 0;
}

static int is_roman_trigger(const char *w)
{
    static const char *triggers[] = { "Chapter", "Book", "Part", "Volume", "Act", "Scene", "Section",
                                      "War", "Phase", "Season", "Episode", "Article", "Psalm", "Canto" };

    for (size_t i = 0; i < sizeof(triggers) / sizeof(triggers[0]); i++)
        if (strcmp(w, triggers[i]) == 0)
            return 1;
    return 0;
}

/* ---- abbreviations ------------------------------------------------------------------------ */

typedef struct {
    const char *abbr;      /* without the period */
    const char *say;
    const char *say_alt;   /* when the next word is not capitalised (Drive, Street) */
    int title;             /* comes before a name: never ends a sentence */
} tn_abbrev;

static const tn_abbrev ABBREVS[] = {
    { "Mr", "Mister", NULL, 1 }, { "Mrs", "Missus", NULL, 1 }, { "Ms", "Miz", NULL, 1 },
    { "Dr", "Doctor", "Drive", 1 }, { "St", "Saint", "Street", 1 }, { "Prof", "Professor", NULL, 1 },
    { "Gen", "General", NULL, 1 }, { "Capt", "Captain", NULL, 1 }, { "Lt", "Lieutenant", NULL, 1 },
    { "Col", "Colonel", NULL, 1 }, { "Sgt", "Sergeant", NULL, 1 }, { "Rev", "Reverend", NULL, 1 },
    { "Hon", "Honorable", NULL, 1 }, { "Mt", "Mount", NULL, 1 }, { "Fr", "Father", NULL, 1 },
    { "Jr", "Junior", NULL, 0 }, { "Sr", "Senior", NULL, 0 }, { "vs", "versus", NULL, 1 },
    { "etc", "et cetera", NULL, 0 }, { "approx", "approximately", NULL, 1 }, { "Fig", "figure", NULL, 1 },
    { "Vol", "volume", NULL, 1 }, { "Ave", "Avenue", NULL, 0 }, { "Blvd", "Boulevard", NULL, 0 },
    { "Rd", "Road", NULL, 0 }, { "Ltd", "Limited", NULL, 0 }, { "Dept", "Department", NULL, 0 },
    { "Inc", "Incorporated", NULL, 0 }, { "No", "number", NULL, 1 },
    { "Jan", "January", NULL, 1 }, { "Feb", "February", NULL, 1 }, { "Mar", "March", NULL, 1 },
    { "Apr", "April", NULL, 1 }, { "Jun", "June", NULL, 1 }, { "Jul", "July", NULL, 1 },
    { "Aug", "August", NULL, 1 }, { "Sep", "September", NULL, 1 }, { "Sept", "September", NULL, 1 },
    { "Oct", "October", NULL, 1 }, { "Nov", "November", NULL, 1 }, { "Dec", "December", NULL, 1 },
};

static const tn_abbrev *find_abbrev(const char *w)
{
    for (size_t i = 0; i < sizeof(ABBREVS) / sizeof(ABBREVS[0]); i++)
        if (strcmp(w, ABBREVS[i].abbr) == 0)
            return &ABBREVS[i];
    return NULL;
}

static int month_index(const char *w)
{
    for (int m = 0; m < 12; m++)
        if (strcmp(w, MONTHS[m]) == 0)
            return m + 1;
    return 0;
}

/* After a month word at q: " 5", " 5th", " 5, 2024" -> ordinal day [, year]. */
static const char *month_day(pn_text_buf *b, const char *q)
{
    tn_number day, year;
    const char *r = q, *s;

    if (*r != ' ' || !isdigit((unsigned char)r[1]))
        return NULL;
    s = tn_parse_number(r + 1, &day);
    if (day.frac || day.int_value < 1 || day.int_value > 31 || day.int_digits > 2)
        return NULL;
    if ((strncasecmp(s, "st", 2) == 0 || strncasecmp(s, "nd", 2) == 0 || strncasecmp(s, "rd", 2) == 0 ||
         strncasecmp(s, "th", 2) == 0) && !isalpha((unsigned char)s[2]))
        s += 2;
    else if (isalpha((unsigned char)*s))
        return NULL;
    pn_num_ordinal(b, day.int_value);
    if (s[0] == ',' && s[1] == ' ' && isdigit((unsigned char)s[2])) {
        const char *t = tn_parse_number(s + 2, &year);

        if (year.int_digits == 4 && !year.frac && !isalnum((unsigned char)*t)) {
            pn_tb_putc(b, ',');
            pn_num_year(b, year.int_value);
            return t;
        }
    }
    return s;
}

/* "e.g.", "i.e.", "U.S.": letters each followed by a period. Returns the end or NULL. */
static const char *dotted_acronym(pn_text_buf *b, const char *p)
{
    const char *q = p;
    char letters[16];
    int n = 0;

    while (isalpha((unsigned char)q[0]) && q[1] == '.' && n < 15) {
        letters[n++] = q[0];
        q += 2;
        if (!isalpha((unsigned char)q[0]) || (isalpha((unsigned char)q[1]) && q[1] != '.'))
            break;
    }
    if (n < 2 || isalpha((unsigned char)*q))
        return NULL;
    letters[n] = 0;
    if (strcasecmp(letters, "eg") == 0)
        pn_tb_word(b, "for example");
    else if (strcasecmp(letters, "ie") == 0)
        pn_tb_word(b, "that is");
    else
        for (int i = 0; i < n; i++) {
            char one[2] = { (char)toupper((unsigned char)letters[i]), 0 };
            pn_tb_word(b, one);
        }
    if (at_text_end(q))
        pn_tb_putc(b, '.');
    return q;
}

const char *tn_say_word(pn_text_buf *b, const char *text, const char *p)
{
    char w[TN_WORD_MAX], prev[TN_WORD_MAX];
    const char *q = p, *r;
    const tn_abbrev *ab;
    size_t n = 0;
    int month, roman;

    if ((r = dotted_acronym(b, p)) != NULL)
        return r;
    while ((isalpha((unsigned char)*q) || (*q == '\'' && isalpha((unsigned char)q[1]))) && n < TN_WORD_MAX - 1)
        w[n++] = *q++;
    w[n] = 0;
    if (*q == '.' && (ab = find_abbrev(w)) != NULL &&
        (strcmp(w, "No") != 0 || (q[1] == ' ' && isdigit((unsigned char)q[2])))) {
        int capital_next = next_is_capital(q + 1);

        pn_tb_word(b, (ab->say_alt && !capital_next) ? ab->say_alt : ab->say);
        q++;
        if ((month = month_index((ab->say))) != 0 && (r = month_day(b, q)) != NULL)
            return r;
        if (at_text_end(q) || (!ab->title && capital_next))
            pn_tb_putc(b, '.');
        return q;
    }
    if ((month = month_index(w)) != 0) {
        pn_tb_word(b, w);
        if ((r = month_day(b, q)) != NULL)
            return r;
        return q;
    }
    if ((roman = roman_value(w, n)) >= 1 && !isalpha((unsigned char)*q) && previous_word(text, p, prev)) {
        if (is_roman_trigger(prev)) {
            pn_num_cardinal(b, (uint64_t)roman);
            return q;
        }
        if (roman >= 2 && isupper((unsigned char)prev[0]) && strcmp(w, "I") != 0 &&
            !find_abbrev(prev) && n <= 6) {
            pn_tb_word(b, "the");
            pn_num_ordinal(b, (uint64_t)roman);
            return q;
        }
    }
    pn_tb_word(b, w);
    return q;
}
