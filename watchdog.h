// The watchdog's limits (MK_WATCHDOG) and its clock, for every wait that gives up on a GPU which does not finish: the
// engine's (Impl::wait_event), the weight upload's (Uploader::wait_done) and the keep-warm load's (capi.cpp). Host only (no
// CUDA).
#pragma once

#include <algorithm>
#include <chrono>

#include "env_num.h"

namespace mkwd {

// MK_WATCHDOG: the seconds a decode launch may take (0: plain waits). Finite: with NaN a wait would never time out
constexpr double LIMIT = 60.0;
inline double limit_env() { return mkenv::env_num("MK_WATCHDOG", LIMIT, "seconds (0: plain waits)"); }
// the limit of the waits for work that may take longer than a decode launch: at least 120 s (0: none)
inline double limit_long(double limit) { return limit > 0.0 ? std::max(limit, 120.0) : 0.0; }

// The seconds a wait has polled for. The time between two polls counts as at most one second (a quarter of a limit under
// 4 s): a longer gap means that this process did not run (it was stopped, the PC slept), and then the GPU may have stood
// still too, or finished unseen. So a wait gives up only on a poll that it makes after over() turned true, never on one made
// before such a gap.
class WaitClock {
    using Clock = std::chrono::steady_clock;

  public:
    explicit WaitClock(double limit) : limit_(limit), step_(std::min(1.0, limit / 4.0)), last_(Clock::now()) {}
    // adds the time since the last call (or the start); the seconds so far
    double poll() {
        const Clock::time_point now = Clock::now();
        s_ += std::min(std::chrono::duration<double>(now - last_).count(), step_);
        last_ = now;
        return s_;
    }
    bool over() const { return s_ > limit_; }
    void restart() {
        s_ = 0.0;
        last_ = Clock::now();
    }

  private:
    double limit_, step_, s_ = 0.0;
    Clock::time_point last_;
};

} // namespace mkwd
