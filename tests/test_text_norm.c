/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_text_norm.c
 * @brief  The 100-line number / date / abbreviation set as a table: each input line and the
 *         words the normaliser must produce (US English), plus number-word unit checks.
 *
 * @status None
 * @issues None
 * @todo   None
 */
#include "../src/text/text_norm.h"

#include <stdlib.h>
#include <string.h>

#include "../src/text/text_num.h"
#include "audio_check.h"

static const struct { const char *in, *want; } CASES[] = {
    /* cardinals */
    { "0", "zero" },
    { "7", "seven" },
    { "13", "thirteen" },
    { "42", "forty-two" },
    { "100", "one hundred" },
    { "101", "one hundred one" },
    { "999", "nine hundred ninety-nine" },
    { "1,000", "one thousand" },
    { "12,345", "twelve thousand three hundred forty-five" },
    { "1,000,000", "one million" },
    { "3,402,019", "three million four hundred two thousand nineteen" },
    { "2,500,000,000", "two billion five hundred million" },
    { "There are 365 days.", "There are three hundred sixty-five days." },
    { "It costs 15 cents.", "It costs fifteen cents." },
    { "Only 1 left", "Only one left" },
    { "-5 degrees", "minus five degrees" },
    { "007", "zero zero seven" },
    { "123456789012345678901", "one two three four five six seven eight nine zero one two three four five six seven eight nine zero one" },
    /* decimals */
    { "3.14", "three point one four" },
    { "0.5", "zero point five" },
    { "2.05", "two point zero five" },
    { "It rose 1.5 million", "It rose one point five million" },
    /* ordinals */
    { "1st", "first" },
    { "2nd", "second" },
    { "3rd", "third" },
    { "4th", "fourth" },
    { "11th", "eleventh" },
    { "12th", "twelfth" },
    { "21st", "twenty-first" },
    { "22nd", "twenty-second" },
    { "33rd", "thirty-third" },
    { "100th", "one hundredth" },
    { "101st", "one hundred first" },
    { "the 20th century", "the twentieth century" },
    /* years and decades */
    { "in 1984", "in nineteen eighty-four" },
    { "in 1905", "in nineteen oh five" },
    { "in 1900", "in nineteen hundred" },
    { "in 2000", "in two thousand" },
    { "in 2007", "in two thousand seven" },
    { "in 2010", "in twenty ten" },
    { "in 2024", "in twenty twenty-four" },
    { "in 1066", "in one thousand sixty-six" },
    { "the 1990s", "the nineteen nineties" },
    { "the 1800s", "the eighteen hundreds" },
    { "the 80s", "the eighties" },
    { "1939-1945", "nineteen thirty-nine to nineteen forty-five" },
    { "1914-18", "nineteen fourteen to nineteen eighteen" },
    /* currency */
    { "$5", "five dollars" },
    { "$1", "one dollar" },
    { "$5.50", "five dollars and fifty cents" },
    { "$1.01", "one dollar and one cent" },
    { "$0.99", "ninety-nine cents" },
    { "$12,000", "twelve thousand dollars" },
    { "$2.5 million", "two point five million dollars" },
    { "$3M", "three million dollars" },
    { "$4bn", "four billion dollars" },
    { "\xC2\xA3" "20", "twenty pounds" },
    { "\xC2\xA3" "1.50", "one pound and fifty pence" },
    { "\xE2\x82\xAC" "100", "one hundred euros" },
    /* percent */
    { "50%", "fifty percent" },
    { "3.5%", "three point five percent" },
    { "100%", "one hundred percent" },
    /* times */
    { "3:30", "three thirty" },
    { "3:05", "three oh five" },
    { "3:00", "three o'clock" },
    { "10:15 am", "ten fifteen a m" },
    { "7:45 p.m.", "seven forty-five p m." },   /* ends the text: the stop stays */
    { "at 7:45 p.m. today", "at seven forty-five p m today" },
    { "9 pm", "nine p m" },
    { "11am", "eleven a m" },
    { "12:00 PM", "twelve p m" },
    /* dates */
    { "January 5", "January fifth" },
    { "March 3rd", "March third" },
    { "July 4, 1776", "July fourth, seventeen seventy-six" },
    { "Jan. 15, 2024", "January fifteenth, twenty twenty-four" },
    { "12/25/2024", "December twenty-fifth, twenty twenty-four" },
    { "On Dec. 31 we", "On December thirty-first we" },
    /* fractions and ranges */
    { "1/2", "one half" },
    { "3/4", "three quarters" },
    { "2/3", "two thirds" },
    { "5/8", "five eighths" },
    { "1/3 cup", "one third cup" },
    { "pages 10-20", "pages ten to twenty" },
    { "ages 5\xE2\x80\x93" "7", "ages five to seven" },
    /* phone-style digit groups */
    { "call 555-1234", "call five five five, one two three four" },
    { "800-555-0199", "eight zero zero, five five five, zero one nine nine" },
    /* units */
    { "5 km", "five kilometers" },
    { "1 km", "one kilometer" },
    { "60 mph", "sixty miles per hour" },
    { "2.5 kg", "two point five kilograms" },
    { "6 ft", "six feet" },
    { "16 GB", "sixteen gigabytes" },
    /* abbreviations and titles */
    { "Mr. Smith", "Mister Smith" },
    { "Dr. Jones lives on Elm Dr. now", "Doctor Jones lives on Elm Drive now" },
    { "St. Louis", "Saint Louis" },
    { "Main St. is", "Main Street is" },
    { "apples, pears, etc.", "apples, pears, et cetera." },
    { "e.g. this", "for example this" },
    { "the U.S. army", "the U S army" },
    { "No. 5", "number five" },
    { "No. I won't", "No. I won't" },
    { "cats vs. dogs", "cats versus dogs" },
    /* roman numerals */
    { "Chapter IV", "Chapter four" },
    { "Henry VIII", "Henry the eighth" },
    { "World War II", "World War two" },
    { "I am here", "I am here" },
    /* symbols and glued letters */
    { "salt & pepper", "salt and pepper" },
    { "2 + 2 = 4", "two plus two equals four" },
    { "#1 fan", "number one fan" },
    { "a 3D film", "a three D film" },
    { "MP3", "MP three" },
    { "72\xC2\xB0" "F", "seventy-two degrees Fahrenheit" },
};

static void check_cases(void)
{
    size_t n = sizeof(CASES) / sizeof(CASES[0]);

    CHECK(n >= 100, "the set has %zu lines (want >= 100)", n);
    for (size_t i = 0; i < n; i++) {
        char *got = pn_text_normalize(CASES[i].in);
        CHECK(got && strcmp(got, CASES[i].want) == 0, "\"%s\" -> \"%s\" (want \"%s\")", CASES[i].in,
              got ? got : "(null)", CASES[i].want);
        free(got);
    }
}

static void check_number_words(void)
{
    pn_text_buf b = { 0 };

    pn_num_cardinal(&b, 18446744073709551615ull);
    CHECK(strcmp(b.s, "eighteen quintillion four hundred forty-six quadrillion seven hundred forty-four "
                      "trillion seventy-three billion seven hundred nine million five hundred fifty-one "
                      "thousand six hundred fifteen") == 0, "uint64 max: %s", b.s);
    free(b.s);
    memset(&b, 0, sizeof(b));
    pn_num_ordinal(&b, 90);
    CHECK(strcmp(b.s, "ninetieth") == 0, "ninetieth: %s", b.s);
    free(b.s);
}

int main(void)
{
    check_cases();
    check_number_words();
    return check_report("test_text_norm");
}
