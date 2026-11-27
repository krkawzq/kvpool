//! Selective write-back (package C1): admission over
//! `BlockIndex::take_writebacks` (hit at least once, long chains, or host
//! pressure above the watermark), copy and header, `finish_writeback`.
