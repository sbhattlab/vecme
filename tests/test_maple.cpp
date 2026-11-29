// Unit tests for the .maple reader: the same alignment as FASTA, input errors.
#include <gtest/gtest.h>
#include <omp.h>

#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fasta.hpp"
#include "io.hpp"
#include "io_test_helpers.hpp"
#include "maple.hpp"

// The same alignment as FASTA and as .maple (reference + differences) packs to the same bitplanes.
TEST(Maple, SameAlignmentAsFasta) {
    const std::string fa = temp_path("m.fa"), mp = temp_path("m.maple");
    write_file(fa, ">s1\nACGTACGTAC\n>s2 descr\nACGTnnnTAC\n>s3\nTCGTAC-tAR\n>s4\nACGTACGTAC\n");
    write_file(mp, ">ref\nACGTAC\nGTAC\n"
                   ">s1\n"
                   ">s2 descr\nn 5 3\n"
                   ">s3\nT 1\n- 7\nr 10\nt 8\n\n"
                   ">s4\n");
    const vecme::Alignment a = vecme::read_fasta(fa), b = vecme::read_alignment(mp);
    EXPECT_EQ(b.n_taxa, 4);
    EXPECT_EQ(b.n_sites, 10);
    EXPECT_EQ(b.names, a.names);
    EXPECT_EQ(b.packed, a.packed);
}

TEST(Maple, RejectsBadInput) {
    const std::string p = temp_path("bad.maple");
    write_file(p, "A 3\n");
    EXPECT_THROW(vecme::read_maple(p), std::runtime_error); // no reference
    write_file(p, ">ref\nACGT\n>s\nA 5\n");
    EXPECT_THROW(vecme::read_maple(p), std::runtime_error); // outside the reference
    write_file(p, ">ref\nACGT\n>s\nn 3 3\n");
    EXPECT_THROW(vecme::read_maple(p), std::runtime_error); // runs past the end
    write_file(p, ">ref\nACGT\n>s\nn 2 9223372036854775807\n");
    EXPECT_THROW(vecme::read_maple(p), std::runtime_error); // a length that would overflow
    write_file(p, ">ref\nACGT\n>s\nA x\n");
    EXPECT_THROW(vecme::read_maple(p), std::runtime_error); // not a position
    write_file(p, ">ref\nACGT\n>s\n>s\n");
    EXPECT_THROW(vecme::read_maple(p), std::runtime_error); // duplicate name
    write_file(p, ">ref\nACGT\n");
    EXPECT_THROW(vecme::read_maple(p), std::runtime_error); // no sequences
}

// A random alignment as FASTA and as .maple reads to the same bitplanes at any number of threads: single sites, runs of
// missing sites across word boundaries, lowercase, gaps, a later difference over an earlier one, Windows line endings
// and trailing spaces.
TEST(Maple, SameAsFastaAtAnyThreadCount) {
    const int default_threads = omp_get_max_threads();
    const int n = 60, length = 200;
    const std::string bases = "ACGT", singles = "ACGTacgtUu-nRY";
    std::mt19937 rng(3);
    std::string ref;
    for (int i = 0; i < length; ++i)
        ref.push_back(bases[rng() % 4]);
    std::string fasta, maple = ">reference\n";
    for (int i = 0; i < length; i += 60)
        maple += ref.substr(i, 60) + "\n";
    for (int x = 0; x < n; ++x) {
        const std::string name = "s" + std::to_string(x), eol = x % 4 == 0 ? " \r\n" : "\n";
        std::string seq = ref;
        maple += ">" + name + eol;
        const int n_changes = (int)(rng() % 6);
        for (int c = 0; c < n_changes; ++c) {
            const int pos = 1 + (int)(rng() % length);
            if (rng() % 3 == 0) { // a run of missing sites
                const int span = 1 + (int)(rng() % (length - pos + 1));
                const char code = rng() % 2 ? 'n' : '-';
                maple += std::string(1, code) + " " + std::to_string(pos) + " " + std::to_string(span) + eol;
                for (int i = pos - 1; i < pos - 1 + span; ++i)
                    seq[i] = code;
            } else {
                const char code = singles[rng() % singles.size()];
                maple += std::string(1, code) + " " + std::to_string(pos) + eol;
                seq[pos - 1] = code;
            }
            if (rng() % 7 == 0)
                maple += eol; // a blank line
        }
        fasta += ">" + name + "\n" + seq + "\n";
    }
    const std::string fa = temp_path("threads.fa"), mp = temp_path("threads.maple");
    write_file(fa, fasta);
    write_file(mp, maple);
    omp_set_num_threads(1);
    const vecme::Alignment expected = vecme::read_fasta(fa);
    for (const int threads : {1, 2, 3, 8}) {
        omp_set_num_threads(threads);
        const vecme::Alignment b = vecme::read_maple(mp);
        EXPECT_EQ(b.n_taxa, n) << threads;
        EXPECT_EQ(b.n_sites, length) << threads;
        EXPECT_EQ(b.names, expected.names) << threads;
        EXPECT_EQ(b.packed, expected.packed) << threads;
    }
    omp_set_num_threads(default_threads);
}

// With several errors in a file, the first one in the file is reported, whatever the number of threads.
TEST(Maple, ReportsTheFirstErrorAtAnyThreadCount) {
    const int default_threads = omp_get_max_threads();
    // A reference of 8 sites (lines 1-2) and 40 sequences of two lines each (sequence k's header on line 2k + 3)
    auto file = [](const std::vector<std::pair<int, std::string>> &changes) {
        std::vector<std::string> records(40);
        for (int k = 0; k < 40; ++k)
            records[k] = ">s" + std::to_string(k) + "\nA 3\n";
        for (const auto &[k, record] : changes)
            records[k] = record;
        std::string text = ">ref\nACGTACGT\n";
        for (const auto &r : records)
            text += r;
        return text;
    };
    const std::vector<std::pair<std::string, std::string>> cases = {
        {file({{5, ">s5\nA x\n"}, {20, ">s1\nA 3\n"}}), ":14: expected '<character> <position> [<length>]', got 'A x'"},
        {file({{5, ">s1\nA 3\n"}, {20, ">s20\nA 9\n"}}), "duplicate name 's1'"},
        {file({{5, ">s5\nn 7 3\n"}, {20, ">\nA 3\n"}}),
         ":14: position 7, length 3: outside the reference (sites 1..8)"},
        {file({{5, ">s1\nA 99\n"}}), "duplicate name 's1'"}, // the name, before its differences
    };
    const std::string p = temp_path("errors.maple");
    for (const auto &[text, message] : cases) {
        write_file(p, text);
        for (const int threads : {1, 8}) {
            omp_set_num_threads(threads);
            try {
                vecme::read_maple(p);
                ADD_FAILURE() << "no error: " << message;
            } catch (const std::runtime_error &e) {
                EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << threads << ": " << e.what();
            }
        }
    }
    omp_set_num_threads(default_threads);
}
