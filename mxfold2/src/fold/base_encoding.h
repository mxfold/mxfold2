#pragma once

#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Base ID type: supports up to 65,536 different base types
using base_id = uint16_t;

// Reserved base IDs for standard bases (ASCII-compatible for backward compatibility)
constexpr base_id BASE_ID_A = 'A';
constexpr base_id BASE_ID_C = 'C';
constexpr base_id BASE_ID_G = 'G';
constexpr base_id BASE_ID_U = 'U';
constexpr base_id BASE_ID_a = 'a';
constexpr base_id BASE_ID_c = 'c';
constexpr base_id BASE_ID_g = 'g';
constexpr base_id BASE_ID_u = 'u';

// Invalid base ID
constexpr base_id BASE_ID_INVALID = 0xFFFF;

class BaseEncoding {
public:
    BaseEncoding() : next_id_(256) {
        // Initialize standard ASCII bases (0-255 are reserved for ASCII)
        for (uint16_t i = 0; i < 256; ++i) {
            char32_t ch = static_cast<char32_t>(i);
            char_to_id_[ch] = static_cast<base_id>(i);
            if (id_to_char_.size() <= i) {
                id_to_char_.resize(i + 1);
            }
            id_to_char_[i] = ch;
        }
        // Initialize canonical map: by default, each base maps to itself
        canonical_map_.resize(256);
        for (base_id i = 0; i < 256; ++i) {
            canonical_map_[i] = i;
        }
        // Set standard lowercase -> uppercase canonical mappings
        canonical_map_['a'] = 'A';
        canonical_map_['c'] = 'C';
        canonical_map_['g'] = 'G';
        canonical_map_['u'] = 'U';
    }

    // Register a new base character with its canonical (parent) base
    // Returns the assigned base_id
    base_id register_base(char32_t ch, base_id canonical) {
        auto it = char_to_id_.find(ch);
        if (it != char_to_id_.end()) {
            // Already registered, update canonical mapping
            canonical_map_[it->second] = canonical;
            return it->second;
        }

        // Assign new ID
        base_id new_id = next_id_++;
        char_to_id_[ch] = new_id;

        // Expand vectors as needed
        if (id_to_char_.size() <= new_id) {
            id_to_char_.resize(new_id + 1);
        }
        id_to_char_[new_id] = ch;

        if (canonical_map_.size() <= new_id) {
            canonical_map_.resize(new_id + 1);
        }
        canonical_map_[new_id] = canonical;

        return new_id;
    }

    // Register a base using a UTF-8 code string (single character)
    base_id register_base(const std::string& utf8_char, base_id canonical) {
        char32_t ch = decode_first_char(utf8_char);
        return register_base(ch, canonical);
    }

    // Get the canonical (parent) base ID for a given base ID
    base_id get_canonical(base_id id) const {
        if (id < canonical_map_.size()) {
            return canonical_map_[id];
        }
        return id; // Return itself if not found
    }

    // Get the base_id for a char32_t character
    base_id get_id(char32_t ch) const {
        auto it = char_to_id_.find(ch);
        if (it != char_to_id_.end()) {
            return it->second;
        }
        return BASE_ID_INVALID;
    }

    // Get the base_id for a single-byte ASCII character
    base_id get_id(char ch) const {
        return static_cast<base_id>(static_cast<unsigned char>(ch));
    }

    // Get the char32_t for a base_id
    char32_t get_char(base_id id) const {
        if (id < id_to_char_.size()) {
            return id_to_char_[id];
        }
        return 0;
    }

    // Encode a UTF-8 string sequence into a vector of base_ids
    std::vector<base_id> encode(const std::string& utf8_seq) const {
        std::vector<base_id> result;
        result.reserve(utf8_seq.size()); // May be smaller for multibyte chars

        size_t i = 0;
        while (i < utf8_seq.size()) {
            char32_t ch;
            size_t bytes = decode_utf8_char(utf8_seq, i, ch);
            if (bytes == 0) {
                // Invalid UTF-8, treat as single byte
                ch = static_cast<unsigned char>(utf8_seq[i]);
                bytes = 1;
            }

            base_id id = get_id(ch);
            if (id == BASE_ID_INVALID) {
                if (ch >= 256) {
                    std::cerr << "Warning: unknown Unicode character U+"
                              << std::hex << static_cast<uint32_t>(ch) << std::dec
                              << " in sequence, treating as unknown base" << std::endl;
                }
                id = (ch < 256) ? static_cast<base_id>(ch) : 0;
            }
            result.push_back(id);
            i += bytes;
        }

        return result;
    }

    // Get unique base IDs from a sequence
    std::unordered_set<base_id> get_unique_bases(const std::vector<base_id>& seq_ids) const {
        return std::unordered_set<base_id>(seq_ids.begin(), seq_ids.end());
    }

    // Check if a base_id is a standard ASCII base
    static bool is_ascii_base(base_id id) {
        return id < 256;
    }

    // Only canonical RNA letters are case-insensitive. B/b, L/l, etc.
    // are distinct MODOMICS entries, and T denotes 5-methyluridine.
    static base_id to_lower(base_id id) {
        switch (id) {
            case 'A': case 'C': case 'G': case 'U': return id + ('a' - 'A');
            default: return id;
        }
    }

private:
    std::unordered_map<char32_t, base_id> char_to_id_;
    std::vector<char32_t> id_to_char_;
    std::vector<base_id> canonical_map_;  // Maps each base_id to its canonical (parent) base
    base_id next_id_;  // Next available ID for new bases

    // Decode a single UTF-8 character from a string starting at position pos
    // Returns the number of bytes consumed (0 if invalid)
    static size_t decode_utf8_char(const std::string& s, size_t pos, char32_t& out) {
        if (pos >= s.size()) {
            return 0;
        }

        unsigned char c = static_cast<unsigned char>(s[pos]);

        if ((c & 0x80) == 0) {
            // Single byte (ASCII)
            out = c;
            return 1;
        } else if ((c & 0xE0) == 0xC0) {
            // Two bytes
            if (pos + 1 >= s.size()) return 0;
            unsigned char c2 = static_cast<unsigned char>(s[pos + 1]);
            if ((c2 & 0xC0) != 0x80) return 0;
            out = ((c & 0x1F) << 6) | (c2 & 0x3F);
            return 2;
        } else if ((c & 0xF0) == 0xE0) {
            // Three bytes
            if (pos + 2 >= s.size()) return 0;
            unsigned char c2 = static_cast<unsigned char>(s[pos + 1]);
            unsigned char c3 = static_cast<unsigned char>(s[pos + 2]);
            if ((c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80) return 0;
            out = ((c & 0x0F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
            return 3;
        } else if ((c & 0xF8) == 0xF0) {
            // Four bytes
            if (pos + 3 >= s.size()) return 0;
            unsigned char c2 = static_cast<unsigned char>(s[pos + 1]);
            unsigned char c3 = static_cast<unsigned char>(s[pos + 2]);
            unsigned char c4 = static_cast<unsigned char>(s[pos + 3]);
            if ((c2 & 0xC0) != 0x80 || (c3 & 0xC0) != 0x80 || (c4 & 0xC0) != 0x80) return 0;
            out = ((c & 0x07) << 18) | ((c2 & 0x3F) << 12) | ((c3 & 0x3F) << 6) | (c4 & 0x3F);
            return 4;
        }

        return 0; // Invalid UTF-8
    }

    // Decode the first character from a UTF-8 string
    static char32_t decode_first_char(const std::string& s) {
        char32_t ch = 0;
        decode_utf8_char(s, 0, ch);
        return ch;
    }
};

// Global encoding instance for shared use
inline BaseEncoding& get_global_encoding() {
    static BaseEncoding instance;
    return instance;
}
