#pragma once
#include <ucontext.h>

#include <chrono>
#include <exception>
#include <functional>

#include "direct_reads.h"

// Each lane is a separate closed-loop query stream. Only a wait for missing
// completions yields. The worker submits everything already prepared by runnable
// lanes before blocking for one completion.
struct SubmissionTotals {
    uint64_t calls = 0, sqes = 0, nanoseconds = 0;
};
class QueryGroup final : public SharedReadQueue {
    struct Lane {
        ucontext_t context{};
        std::vector<uint8_t> stack = std::vector<uint8_t>(96 * 1024);
        DirectReads* waiting = nullptr;
        unsigned minimum = 0;
        bool finished = false;
    };
    struct Owner {
        DirectReads* reader = nullptr;
        unsigned slot = 0;
    };
    std::vector<Lane> lanes_;
    DirectReads ring_;
    std::vector<Owner> owners_;
    std::vector<unsigned> free_, events_;
    std::function<void()> body_;
    std::exception_ptr failure_;
    ucontext_t driver_{};
    unsigned current_ = 0, prepared_ = 0, inflight_ = 0;
    SubmissionTotals totals_{};
    bool batch_;
    void
    flush() {
        if (!prepared_)
            return;
        auto start = std::chrono::steady_clock::now();
        totals_.calls += ring_.submit();
        totals_.nanoseconds +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        totals_.sqes += prepared_;
        inflight_ += prepared_;
        prepared_ = 0;
    }
    static QueryGroup&
    active() {
        return *static_cast<QueryGroup*>(active_read_queue);
    }
    static void
    dispatch() {
        auto& group = active();
        try {
            group.body_();
        } catch (...) {
            if (!group.failure_)
                group.failure_ = std::current_exception();
        }
        group.lanes_[group.current_].finished = true;
        // Returning through uc_link resumes the driver on this same OS thread.
    }
    void
    reap(unsigned min) {
        ring_.reap(min, events_);
        for (unsigned token : events_) {
            auto& owner = owners_.at(token);
            if (!owner.reader || !inflight_)
                throw std::logic_error("orphaned group completion");
            owner.reader->deliver(owner.slot);
            owner = {};
            free_.push_back(token);
            --inflight_;
        }
    }

 public:
    QueryGroup(unsigned count, unsigned width, bool batch)
        : lanes_(count), ring_(count * width, 4096, true), owners_(count * width), batch_(batch) {
        for (unsigned i = 0; i < owners_.size(); ++i) free_.push_back(i);
    }
    void
    stage(DirectReads* source, unsigned slot, int fd, uint32_t bytes, uint64_t offset, uint8_t* destination) override {
        if (free_.empty())
            throw std::logic_error("combined per-query credits exceeded");
        auto token = free_.back();
        free_.pop_back();
        owners_[token] = {source, slot};
        ring_.prepare_into(token, fd, bytes, offset, destination);
        ++prepared_;
    }
    void
    logical_flush() override {
        if (!batch_)
            flush();
    }
    void
    wait_for(DirectReads* source, unsigned minimum) override {
        auto& lane = lanes_[current_];
        lane.waiting = source;
        lane.minimum = minimum;
        if (swapcontext(&lane.context, &driver_) < 0)
            throw std::runtime_error("could not yield query lane");
    }
    SubmissionTotals
    run(std::function<void()> body) {
        if (active_read_queue || inflight_ || prepared_)
            throw std::logic_error("dirty group state");
        body_ = std::move(body);
        failure_ = nullptr;
        totals_ = {};
        for (auto& lane : lanes_) {
            lane.finished = false;
            lane.waiting = nullptr;
            if (getcontext(&lane.context) < 0)
                throw std::runtime_error("could not create query context");
            lane.context.uc_stack.ss_sp = lane.stack.data();
            lane.context.uc_stack.ss_size = lane.stack.size();
            lane.context.uc_link = &driver_;
            makecontext(&lane.context, &QueryGroup::dispatch, 0);
        }
        struct ActiveGuard {
            ~ActiveGuard() {
                active_query_lane = 0;
                active_read_queue = nullptr;
            }
        } guard;
        active_read_queue = this;
        for (;;) {
            bool finished = true;
            for (unsigned i = 0; i < lanes_.size(); ++i) {
                auto& lane = lanes_[i];
                if (lane.finished)
                    continue;
                finished = false;
                if (lane.waiting && lane.waiting->available() < lane.minimum)
                    continue;
                lane.waiting = nullptr;
                current_ = i;
                active_query_lane = i;
                if (swapcontext(&driver_, &lane.context) < 0)
                    throw std::runtime_error("could not resume query lane");
            }
            if (finished)
                break;
            flush();
            if (inflight_)
                reap(1);
        }
        body_ = {};
        if (inflight_ || prepared_)
            throw std::logic_error("group did not retire its reads");
        if (failure_)
            std::rethrow_exception(failure_);
        return totals_;
    }
};
