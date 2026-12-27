#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

// Cartesian (i,j) access to either a dense matrix or an (i,j-i+D) band.
// Own the NumPy view so the unchecked accessor's backing storage stays alive.
class PairMatrixStorage
{
protected:
    // Keep the original dtype: array_t<float> silently copies FP16 arrays.
    using Array = pybind11::array;

    PairMatrixStorage(pybind11::object obj, const char* name)
        : data_(get_array(obj, name)), bandwidth_(-1)
    {
        if (data_.ndim() != 2)
            throw std::invalid_argument("Pair scores and counts must be 2D arrays");
        if (data_.dtype().kind() != 'f' || (data_.itemsize() != 2 && data_.itemsize() != 4)
            || !data_.dtype().attr("isnative").cast<bool>())
            throw std::invalid_argument("Pair matrices require native float16 or float32 storage");
        half_ = data_.itemsize() == 2;
        values_ = static_cast<const char*>(data_.data());
        row_stride_ = data_.strides(0);
        col_stride_ = data_.strides(1);
        if (pybind11::isinstance<pybind11::dict>(obj))
        {
            auto dict = obj.cast<pybind11::dict>();
            if (dict.contains("pair_bandwidth"))
                bandwidth_ = dict["pair_bandwidth"].cast<int64_t>();
        }
        if (bandwidth_ < -1 || (bandwidth_ >= 0 && data_.shape(1) != 2 * bandwidth_ + 1))
            throw std::invalid_argument("Invalid pair_bandwidth or packed pair-matrix width");
        if (bandwidth_ == -1 && data_.shape(0) != data_.shape(1))
            throw std::invalid_argument("Dense pair matrices must be square");
    }

    bool column(size_t i, size_t j, int64_t& col) const
    {
        if (i >= static_cast<size_t>(data_.shape(0)) || j >= static_cast<size_t>(data_.shape(0)))
            return false;
        col = static_cast<int64_t>(j);
        if (bandwidth_ >= 0)
            col += bandwidth_ - static_cast<int64_t>(i);
        return col >= 0 && col < data_.shape(1);
    }

    static Array get_array(pybind11::object obj, const char* name)
    {
        auto value = pybind11::isinstance<pybind11::dict>(obj)
            ? pybind11::object(obj.cast<pybind11::dict>()[name]) : obj.attr(name);
        if (pybind11::hasattr(value, "detach"))
            value = value.attr("detach")().attr("numpy")();
        auto array = Array::ensure(value);
        if (!array)
            throw std::invalid_argument("Pair matrices must be CPU arrays");
        return array;
    }

    static float read(const char* address, bool half)
    {
        if (!half)
        {
            float value;
            std::memcpy(&value, address, sizeof(value));
            return value;
        }
#if defined(__FLT16_MANT_DIG__) && __FLT16_MANT_DIG__ == 11
        _Float16 value;
        std::memcpy(&value, address, sizeof(value));
        return static_cast<float>(value);
#else
        uint16_t value;
        std::memcpy(&value, address, sizeof(value));
        const uint32_t sign = static_cast<uint32_t>(value & 0x8000) << 16;
        uint32_t exponent = (value >> 10) & 31, mantissa = value & 1023;
        uint32_t bits;
        if (exponent == 0 && mantissa)
        {
            exponent = 113;
            while (!(mantissa & 1024)) { mantissa <<= 1; --exponent; }
            bits = sign | (exponent << 23) | ((mantissa & 1023) << 13);
        }
        else
            bits = sign | (exponent == 31 ? 0x7f800000 : exponent ? (exponent + 112) << 23 : 0)
                        | (mantissa << 13);
        float result;
        std::memcpy(&result, &bits, sizeof(result));
        return result;
#endif
    }

    static void write(char* address, bool half, float value)
    {
        if (!half)
        {
            std::memcpy(address, &value, sizeof(value));
            return;
        }
#if defined(__FLT16_MANT_DIG__) && __FLT16_MANT_DIG__ == 11
        const _Float16 result = static_cast<_Float16>(value);
#else
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        const uint16_t sign = (bits >> 16) & 0x8000;
        const uint32_t mantissa = bits & 0x7fffff;
        int exponent = static_cast<int>((bits >> 23) & 255) - 112;
        uint16_t result;
        if (exponent == 143)
            result = sign | 0x7c00 | (mantissa ? ((mantissa >> 13) | 0x200) : 0);
        else if (exponent >= 31)
            result = sign | 0x7c00;
        else if (exponent < -10)
            result = sign;
        else if (exponent <= 0)
        {
            const unsigned shift = 14 - exponent;
            const uint32_t significand = mantissa | 0x800000;
            const uint32_t rounded = (significand + ((1u << (shift - 1)) - 1)
                                      + ((significand >> shift) & 1)) >> shift;
            result = sign | rounded;
        }
        else
        {
            const uint32_t rounded = mantissa + 0xfff + ((mantissa >> 13) & 1);
            result = sign | ((exponent << 10) + (rounded >> 13));
        }
#endif
        std::memcpy(address, &result, sizeof(result));
    }

    Array data_;
    const char* values_;
    int64_t row_stride_, col_stride_;
    bool half_;
    int64_t bandwidth_;
};

class PairScoreMatrix : private PairMatrixStorage
{
public:
    PairScoreMatrix(pybind11::object obj, const char* name)
        : PairMatrixStorage(obj, name) {}

    float operator()(size_t i, size_t j) const
    {
        int64_t col;
        return column(i, j, col)
            ? read(values_ + static_cast<int64_t>(i) * row_stride_ + col * col_stride_, half_) : 0.0f;
    }

};

class PairCountMatrix : private PairMatrixStorage
{
public:
    // Out-of-band counts represent constants (zero scores), so discard them.
    class Entry
    {
    public:
        Entry(char* value, bool half) : value_(value), half_(half) {}
        void operator+=(float increment)
        {
            if (value_) write(value_, half_, read(value_, half_) + increment);
        }
    private:
        char* value_;
        bool half_;
    };

    PairCountMatrix(pybind11::object obj, const char* name)
        : PairMatrixStorage(obj, name), mutable_values_(static_cast<char*>(data_.mutable_data())) {}

    Entry operator()(size_t i, size_t j)
    {
        int64_t col;
        return Entry(column(i, j, col)
            ? mutable_values_ + static_cast<int64_t>(i) * row_stride_ + col * col_stride_ : nullptr, half_);
    }

private:
    char* mutable_values_;
};
