// Unit tests for the text file the alignment readers share: the file in memory, the headers found in parallel, lines,
// names, the first error.
#include <gtest/gtest.h>
#include <omp.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "io_test_helpers.hpp"
#include "text_file.hpp"

// Every '>' at the start of a line, in file order, whatever the number of threads and the size of their pieces.
TEST(TextFile, FindsHeadersAsASequentialScan) {
    const int default_threads = omp_get_max_threads();
    const std::string alphabet = "ACGT>\n \r";
    std::mt19937 rng(1);
    for (int trial = 0; trial < 50; ++trial) {
        std::string text;
        const int length = 1 + (int)(rng() % 400);
        for (int i = 0; i < length; ++i)
            text.push_back(alphabet[rng() % alphabet.size()]);
        std::vector<int64_t> expected;
        for (int64_t i = 0; i < (int64_t)text.size(); ++i)
            if (text[i] == '>' && (i == 0 || text[i - 1] == '\n'))
                expected.push_back(i);
        for (const int threads : {1, 2, 3, 8}) {
            omp_set_num_threads(threads);
            for (const int64_t min_bytes : {(int64_t)1, (int64_t)7, vecme::HEADER_SCAN_MIN_BYTES})
                EXPECT_EQ(vecme::find_headers(text.data(), (int64_t)text.size(), 0, min_bytes), expected)
                    << "trial " << trial << ", " << threads << " threads, pieces of " << min_bytes;
        }
    }
    omp_set_num_threads(default_threads);
}

TEST(TextFile, HoldsTheFileBytes) {
    const std::string p = temp_path("text.txt");
    write_file(p, ">a\nACGT\r\n");
    const vecme::TextFile file(p);
    EXPECT_EQ(std::string(file.data(), (size_t)file.size()), ">a\nACGT\r\n");
    write_file(p, "");
    EXPECT_EQ(vecme::TextFile(p).size(), 0);
    EXPECT_EQ(vecme::TextFile("/dev/null").size(), 0); // not a regular file: read, not mapped
    EXPECT_THROW(vecme::TextFile(temp_path("missing.txt")), std::runtime_error);
    EXPECT_THROW(vecme::TextFile(testing::TempDir()), std::runtime_error); // a directory
}

// A pipe cannot be mapped: its text is read to the end.
TEST(TextFile, ReadsAPipe) {
    const std::string p = temp_path("pipe.fa");
    unlink(p.c_str());
    ASSERT_EQ(mkfifo(p.c_str(), 0600), 0);
    std::thread writer([&p] { std::ofstream(p) << ">a\nACGT\n"; });
    const vecme::TextFile file(p);
    writer.join();
    EXPECT_EQ(std::string(file.data(), (size_t)file.size()), ">a\nACGT\n");
    unlink(p.c_str());
}

TEST(TextFile, NamesLinesAndHeaders) {
    const std::string t = ">a b\r\nAC\n> \n";
    const int64_t n = (int64_t)t.size();
    EXPECT_EQ(vecme::line_end(t.data(), n, 0), 5);
    EXPECT_EQ(vecme::line_end(t.data(), n, 12), 12); // no '\n' after: the end
    EXPECT_EQ(vecme::line_number(t.data(), 0), 1);
    EXPECT_EQ(vecme::line_number(t.data(), 6), 2);
    EXPECT_EQ(vecme::line_number(t.data(), 9), 3);
    EXPECT_EQ(vecme::header_name(t.data(), 0, vecme::line_end(t.data(), n, 0)), "a"); // no description, no '\r'
    EXPECT_EQ(vecme::header_name(t.data(), 9, vecme::line_end(t.data(), n, 9)), "");  // no name
}

// The earliest offset wins; at the same offset, the lower rank.
TEST(TextFile, KeepsTheFirstError) {
    vecme::InputError first;
    EXPECT_FALSE(first.found());
    vecme::keep_first(first, {10, 0, -1, "b"});
    vecme::keep_first(first, {5, 1, -1, "a"});
    vecme::keep_first(first, {5, -1, -1, "c"});
    vecme::keep_first(first, {7, 0, -1, "d"});
    EXPECT_TRUE(first.found());
    EXPECT_EQ(first.text, "c");
    const std::string t = "x\ny\nz\n";
    try {
        vecme::throw_input_error({4, 0, 4, "bad"}, "f.fa", t.data());
        ADD_FAILURE() << "no error";
    } catch (const std::runtime_error &e) {
        EXPECT_EQ(std::string(e.what()), "f.fa:3: bad");
    }
    try {
        vecme::throw_input_error({4, 0, -1, "bad"}, "f.fa", t.data());
        ADD_FAILURE() << "no error";
    } catch (const std::runtime_error &e) {
        EXPECT_EQ(std::string(e.what()), "f.fa: bad");
    }
}
