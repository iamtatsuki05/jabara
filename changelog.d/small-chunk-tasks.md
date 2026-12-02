### Changed

- A chunk under 64 KiB is coded on the calling thread when no chunk of the same call is on the thread pool, instead of being handed to a pool thread, which cost more than coding it. A checkpoint of many tiny tensors is no longer slower at 8 threads than at 1 thread: for 20,000 tensors of 4 KiB at 8 threads, `compress` took 4.1 s instead of 6.2 s, `verify` 0.61 s instead of 1.85 s, and `decompress` 0.69 s instead of 1.86 s. Archives are the same bytes, and no more than `threads` threads code at once.
