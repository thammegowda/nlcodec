#pragma once
/**
 * @file generator.h
 * @brief C++20 coroutine-based lazy generator for range-for iteration.
 *
 * Adapted from https://en.cppreference.com/w/cpp/coroutine/coroutine_handle
 *
 * A coroutine that returns `Generator<T>` can `co_yield` values one at a time.
 * The caller consumes them with a standard range-for loop:
 * @code
 * Generator<int> iota(int n) {
 *     for (int i = 0; i < n; ++i) co_yield i;
 * }
 * for (auto v : iota(5)) { std::cout << v << '\n'; }
 * @endcode
 */

#include <coroutine>
#include <iostream>
#include <optional>

namespace nlcodec {
    /**
     * Lazy, single-pass generator backed by a C++20 coroutine.
     *
     * `Generator<T>` is move-only and models an input range:
     * `begin()` resumes the coroutine to produce the first value,
     * and each `++it` resumes it to produce the next.
     * The range ends when the coroutine returns (runs to completion).
     *
     * @tparam T Value type yielded by the coroutine (must be movable).
     */
    template<std::movable T>
    class Generator {
    public:
        /** Coroutine promise type required by the C++20 coroutine machinery. */
        struct promise_type {
            Generator<T> get_return_object() {
                return Generator{ Handle::from_promise(*this) };
            }
            static std::suspend_always initial_suspend() noexcept {
                return {};
            }
            static std::suspend_always final_suspend() noexcept {
                return {};
            }
            std::suspend_always yield_value(T value) noexcept {
                current_value = std::move(value);
                return {};
            }
            // Disallow co_await in generator coroutines.
            void await_transform() = delete;
            [[noreturn]]
            static void unhandled_exception() { throw; }

            std::optional<T> current_value;
        };

        using Handle = std::coroutine_handle<promise_type>;

        /** Construct a generator from its coroutine handle (used by the compiler). */
        explicit Generator(const Handle coroutine) :
            m_coroutine{ coroutine } {
        }

        Generator() = default;
        ~Generator() {
            if (m_coroutine) {
                m_coroutine.destroy();
            }
        }

        Generator(const Generator&) = delete;
        Generator& operator=(const Generator&) = delete;

        Generator(Generator&& other) noexcept :
            m_coroutine{ other.m_coroutine } {
            other.m_coroutine = {};
        }
        Generator& operator=(Generator&& other) noexcept {
            if (this != &other) {
                if (m_coroutine) {
                    m_coroutine.destroy();
                }
                m_coroutine = other.m_coroutine;
                other.m_coroutine = {};
            }
            return *this;
        }

        /**
         * Input iterator for range-for support.
         * Compares equal to `std::default_sentinel` when the coroutine is done.
         */
        class Iter {
        public:
            void operator++() {
                m_coroutine.resume();
            }
            const T& operator*() const {
                return *m_coroutine.promise().current_value;
            }
            bool operator==(std::default_sentinel_t) const {
                return !m_coroutine || m_coroutine.done();
            }

            explicit Iter(const Handle coroutine) :
                m_coroutine{ coroutine } {
            }

        private:
            Handle m_coroutine;
        };

        /** Resume the coroutine to produce the first value and return an iterator. */
        Iter begin() {
            if (m_coroutine) {
                m_coroutine.resume();
            }
            return Iter{ m_coroutine };
        }

        /** Sentinel value marking the end of the range. */
        std::default_sentinel_t end() { return {}; }

    private:
        Handle m_coroutine;
    };
}