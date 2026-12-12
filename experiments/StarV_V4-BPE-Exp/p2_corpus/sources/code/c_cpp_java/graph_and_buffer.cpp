#include <algorithm>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace starv_examples {

class FrequencyIndex {
public:
    void add_term(const std::string& term) {
        if (term.empty()) {
            throw std::invalid_argument("term cannot be empty");
        }
        counts_[term] += 1;
    }

    int count_of(const std::string& term) const {
        auto it = counts_.find(term);
        return it != counts_.end() ? it->second : 0;
    }

    std::vector<std::pair<std::string, int>> top_terms(std::size_t limit) const {
        std::vector<std::pair<std::string, int>> items(counts_.begin(), counts_.end());
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) {
                return a.second > b.second;
            }
            return a.first < b.first;
        });
        if (items.size() > limit) {
            items.resize(limit);
        }
        return items;
    }

private:
    std::map<std::string, int> counts_;
};

template <typename T>
T clamp_value(T value, T low, T high) {
    return (value < low) ? low : (value > high ? high : value);
}

class RingBuffer {
public:
    explicit RingBuffer(std::size_t capacity) : buf_(capacity), cap_(capacity) {
        if (capacity == 0) {
            throw std::invalid_argument("capacity must be positive");
        }
    }

    bool push(double v) {
        if (size_ == cap_) {
            return false;
        }
        buf_[tail_] = v;
        tail_ = (tail_ + 1) % cap_;
        size_ += 1;
        return true;
    }

    double pop() {
        if (size_ == 0) {
            throw std::underflow_error("buffer is empty");
        }
        double val = buf_[head_];
        head_ = (head_ + 1) % cap_;
        size_ -= 1;
        return val;
    }

    std::size_t size() const { return size_; }

private:
    std::vector<double> buf_;
    std::size_t cap_;
    std::size_t head_ = 0;
    std::size_t tail_ = 0;
    std::size_t size_ = 0;
};

} // namespace starv_examples
