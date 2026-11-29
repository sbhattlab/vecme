// Unit tests for the FASTA reader: packing into bitplanes, input errors.
#include <gtest/gtest.h>
#include <omp.h>

#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fasta.hpp"
#include "io_test_helpers.hpp"

namespace {

using vecme::WORD_BITS;

bool bit(const vecme::Alignment &a, int taxon, int plane, int site) {
    const int w = site / WORD_BITS, k = site % WORD_BITS; // bit k of word w
    return (a.packed[((size_t)taxon * vecme::N_PLANES + plane) * a.n_words + w] >> k) & 1ULL;
}

} // namespace

TEST(Fasta, PacksPlanesAsTheBundles) {
    const std::string p = temp_path("pack.fa");
    write_file(p, ">a desc\nACGTU-\nNnRY\n>b\nacgtac\ngtac\n");
    const auto aln = vecme::read_fasta(p);
    ASSERT_EQ(aln.n_taxa, 2);
    ASSERT_EQ(aln.n_sites, 10);
    ASSERT_EQ(aln.n_words, 1);
    EXPECT_EQ(aln.names, (std::vector<std::string>{"a", "b"}));
    // taxon a: A C G T U - N n R Y
    EXPECT_TRUE(bit(aln, 0, 0, 0));
    EXPECT_TRUE(bit(aln, 0, 1, 1));
    EXPECT_TRUE(bit(aln, 0, 2, 2));
    EXPECT_TRUE(bit(aln, 0, 3, 3));
    EXPECT_TRUE(bit(aln, 0, 3, 4)); // U counts as T
    for (int site = 5; site < 10; ++site)
        for (int plane = 0; plane < vecme::N_PLANES; ++plane)
            EXPECT_FALSE(bit(aln, 0, plane, site)) << site << " " << plane;
    for (int site = 0; site < 5; ++site)
        EXPECT_TRUE(bit(aln, 0, 4, site));
    // taxon b: lowercase is read as uppercase
    EXPECT_TRUE(bit(aln, 1, 0, 0));
    EXPECT_TRUE(bit(aln, 1, 1, 9));
}

TEST(Fasta, RejectsBadInput) {
    const std::vector<std::pair<std::string, std::string>> cases = {
        {">a\nACGT\n>b\nACG\n", "must be aligned"},
        {">a\nACGT\n>a\nACGT\n", "duplicate name"},
        {"ACGT\n>a\nACGT\n", "before the first"},
        {"", "no sequences"},
    };
    for (const auto &[text, message] : cases) {
        const std::string p = temp_path("bad.fa");
        write_file(p, text);
        try {
            vecme::read_fasta(p);
            ADD_FAILURE() << "no error for: " << text;
        } catch (const std::runtime_error &e) {
            EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << e.what();
        }
    }
}

// Random sequences over a mixed alphabet, wrapped at 60 columns, with a description after each name: the bitplanes
// equal those of a plain letter-by-letter loop, including the zero padding of the last, partial word.
TEST(Fasta, RandomSequencesPackAsALetterByLetterLoop) {
    const std::string alphabet = "ACGTacgtUu-NnRY?";
    const int n = 40, length = 150, n_words = 3; // the last word partial
    std::mt19937 rng(0);
    std::vector<std::string> seqs(n);
    std::string text;
    for (int x = 0; x < n; ++x) {
        for (int i = 0; i < length; ++i)
            seqs[x].push_back(alphabet[rng() % alphabet.size()]);
        text += ">seq" + std::to_string(x) + " some description\n";
        for (int k = 0; k < length; k += 60)
            text += seqs[x].substr(k, 60) + "\n";
    }
    const std::string p = temp_path("random.fa");
    write_file(p, text);
    const auto aln = vecme::read_fasta(p);
    ASSERT_EQ(aln.n_taxa, n);
    ASSERT_EQ(aln.n_sites, length);
    ASSERT_EQ(aln.n_words, n_words);
    std::vector<uint64_t> expected((size_t)n * vecme::N_PLANES * n_words, 0);
    for (int x = 0; x < n; ++x) {
        EXPECT_EQ(aln.names[x], "seq" + std::to_string(x));
        for (int i = 0; i < length; ++i) {
            const char c = seqs[x][i];
            int plane = -1;
            if (c == 'A' || c == 'a')
                plane = 0;
            else if (c == 'C' || c == 'c')
                plane = 1;
            else if (c == 'G' || c == 'g')
                plane = 2;
            else if (c == 'T' || c == 't' || c == 'U' || c == 'u')
                plane = 3;
            if (plane < 0)
                continue;
            uint64_t *row = &expected[(size_t)x * vecme::N_PLANES * n_words];
            row[(size_t)plane * n_words + i / WORD_BITS] |= 1ULL << (i % WORD_BITS);
            row[(size_t)vecme::VALID_PLANE * n_words + i / WORD_BITS] |= 1ULL << (i % WORD_BITS);
        }
    }
    EXPECT_EQ(aln.packed, expected);
}

// The same alignment at any number of threads: records wrapped or on one line, Windows line endings, spaces inside the
// sequence, blank lines, descriptions.
TEST(Fasta, SameAlignmentAtAnyThreadCount) {
    const int default_threads = omp_get_max_threads();
    const std::string alphabet = "ACGTacgtUu-NnRY?";
    const int n = 50, length = 130, n_words = 3; // the last word partial
    std::mt19937 rng(2);
    std::string text = "\n \t\n"; // blank lines before the first record
    std::vector<uint64_t> expected((size_t)n * vecme::N_PLANES * n_words, 0);
    for (int x = 0; x < n; ++x) {
        const std::string eol = x % 4 == 0 ? "\r\n" : "\n";
        text += ">s" + std::to_string(x) + (x % 3 == 0 ? " a description" : "") + eol;
        const int wrap = x % 2 ? 60 : length;
        for (int i = 0; i < length; ++i) {
            const char c = alphabet[rng() % alphabet.size()];
            text.push_back(c);
            if (rng() % 20 == 0)
                text.push_back(rng() % 2 ? ' ' : '\t'); // not a site
            if ((i + 1) % wrap == 0 || i + 1 == length)
                text += eol;
            const int plane = vecme::PLANE_OF[(unsigned char)c];
            if (plane < 0)
                continue;
            uint64_t *row = &expected[(size_t)x * vecme::N_PLANES * n_words];
            row[(size_t)plane * n_words + i / WORD_BITS] |= 1ULL << (i % WORD_BITS);
            row[(size_t)vecme::VALID_PLANE * n_words + i / WORD_BITS] |= 1ULL << (i % WORD_BITS);
        }
        if (x % 5 == 0)
            text += "\n"; // a blank line after the record
    }
    const std::string p = temp_path("threads.fa");
    write_file(p, text);
    for (const int threads : {1, 2, 3, 8}) {
        omp_set_num_threads(threads);
        const auto aln = vecme::read_fasta(p);
        ASSERT_EQ(aln.n_taxa, n) << threads;
        ASSERT_EQ(aln.n_sites, length) << threads;
        ASSERT_EQ(aln.n_words, n_words) << threads;
        for (int x = 0; x < n; ++x)
            EXPECT_EQ(aln.names[x], "s" + std::to_string(x)) << threads;
        EXPECT_EQ(aln.packed, expected) << threads;
    }
    omp_set_num_threads(default_threads);
}

// With several errors in a file, the first one in the file is reported, whatever the number of threads.
TEST(Fasta, ReportsTheFirstErrorAtAnyThreadCount) {
    const int default_threads = omp_get_max_threads();
    // 40 records of two lines each (record k's header on line 2k + 1); `changes` replaces some of them
    auto file = [](const std::vector<std::pair<int, std::string>> &changes) {
        std::vector<std::string> records(40);
        for (int k = 0; k < 40; ++k)
            records[k] = ">s" + std::to_string(k) + "\nACGTACGT\n";
        for (const auto &[k, record] : changes)
            records[k] = record;
        std::string text;
        for (const auto &r : records)
            text += r;
        return text;
    };
    const std::vector<std::pair<std::string, std::string>> cases = {
        {file({{5, ">s5\nACGT\n"}, {20, ">s1\nACGTACGT\n"}, {30, ">\nACGTACGT\n"}}), "sequence 's5' has 4 sites"},
        {file({{5, ">s1\nACGTACGT\n"}, {20, ">\nACGTACGT\n"}, {30, ">s30\nACG\n"}}), "duplicate name 's1'"},
        {file({{5, ">\nACGTACGT\n"}, {20, ">s20\nAC\n"}, {30, ">s1\nACGTACGT\n"}}), ":11: empty sequence name"},
        {file({{4, ">s4\nACG\n"}, {5, ">\nACGTACGT\n"}}), "sequence 's4' has 3 sites"}, // before the next header's
    };
    const std::string p = temp_path("errors.fa");
    for (const auto &[text, message] : cases) {
        write_file(p, text);
        for (const int threads : {1, 8}) {
            omp_set_num_threads(threads);
            try {
                vecme::read_fasta(p);
                ADD_FAILURE() << "no error: " << message;
            } catch (const std::runtime_error &e) {
                EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << threads << ": " << e.what();
            }
        }
    }
    omp_set_num_threads(default_threads);
}
