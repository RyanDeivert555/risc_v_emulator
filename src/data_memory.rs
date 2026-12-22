use std::sync::atomic::{AtomicU64, Ordering};

#[repr(usize)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum DataSize {
    Byte = 1,
    HalfWord = 2,
    Word = 4,
    DoubleWord = 8,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum SignExtend {
    Zero,
    Msb,
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum AddrError {
    Misaligned { addr: u64, proper_align: usize },
    OutOfRange { addr: u64 },
}

struct Slot {
    index: usize,
    shift: u8,
    mask: u64,
}

#[derive(Debug)]
pub struct DataMemory {
    // We need the memory to have a higher alignment, and atomics for future threading
    ram: Box<[AtomicU64]>,
}

impl DataMemory {
    pub fn new(ram_size: u64) -> Self {
        let count = (ram_size as usize).div_ceil(std::mem::size_of::<u64>());

        Self {
            ram: (0..count).map(|_| AtomicU64::default()).collect(),
        }
    }

    pub fn end_addr(&self) -> u64 {
        self.ram.len() as u64 * 8
    }

    fn slot(&self, addr: u64, size: DataSize) -> Result<Slot, AddrError> {
        let index = addr as usize / 8;
        if index >= self.ram.len() {
            return Err(AddrError::OutOfRange { addr });
        }

        let shift = ((addr % 8) * 8) as u8;

        let mask = match size {
            DataSize::Byte => 0xff,
            DataSize::HalfWord => 0xffff,
            DataSize::Word => 0xffff_ffff,
            DataSize::DoubleWord => 0xffff_ffff_ffff_ffff,
        };

        Ok(Slot { index, shift, mask })
    }

    fn aligned_slot(&self, addr: u64, size: DataSize) -> Result<Slot, AddrError> {
        if !addr.is_multiple_of(size as _) {
            Err(AddrError::Misaligned {
                addr,
                proper_align: size as _,
            })
        } else {
            self.slot(addr, size)
        }
    }

    fn check_range(&self, addr: u64, len: u64) -> Result<(), AddrError> {
        let byte_len = (self.ram.len() * std::mem::size_of::<u64>()) as u64;
        let end = addr
            .checked_add(len as _)
            .ok_or(AddrError::OutOfRange { addr })?;

        if end > byte_len {
            Err(AddrError::OutOfRange { addr })
        } else {
            Ok(())
        }
    }

    pub fn check_aligned_access(&self, addr: u64, size: DataSize) -> Result<(), AddrError> {
        self.aligned_slot(addr, size).map(|_| ())
    }

    pub fn read(&self, addr: u64, size: DataSize, extend: SignExtend) -> Result<u64, AddrError> {
        let mut buffer = [0u8; 8];
        self.read_into(addr, &mut buffer[..size as usize])?;
        let raw = u64::from_le_bytes(buffer);

        Ok(match extend {
            SignExtend::Zero => raw,
            SignExtend::Msb => {
                let shift = u64::BITS - (size as u32 * 8);

                ((raw << shift).cast_signed() >> shift).cast_unsigned()
            }
        })
    }

    pub fn write(&self, addr: u64, data: u64, size: DataSize) -> Result<(), AddrError> {
        let buffer = data.to_le_bytes();

        self.write_bytes(addr, &buffer[..size as usize])
    }

    pub fn write_bytes(&self, addr: u64, src: &[u8]) -> Result<(), AddrError> {
        self.check_range(addr, src.len() as _)?;

        let mut done = 0;
        while done < src.len() {
            let cur = addr + done as u64;
            let index = (cur / 8) as usize;
            let byte_offset = (cur % 8) as usize;
            let take = (src.len() - done).min(8 - byte_offset);

            if take == 8 {
                let word = u64::from_le_bytes(src[done..done + 8].try_into().unwrap());
                self.ram[index].store(word, Ordering::Relaxed);
            } else {
                self.ram[index].update(Ordering::Relaxed, Ordering::Relaxed, |raw| {
                    let mut bytes = raw.to_le_bytes();
                    bytes[byte_offset..byte_offset + take].copy_from_slice(&src[done..done + take]);
                    u64::from_le_bytes(bytes)
                });
            }

            done += take;
        }

        Ok(())
    }

    pub fn zero_bytes(&self, addr: u64, len: u64) -> Result<(), AddrError> {
        self.check_range(addr, len)?;

        let mut done = 0;
        while done < len {
            let cur = addr + done;
            let index = (cur / 8) as usize;
            let byte_offset = (cur % 8) as usize;
            let take = (len - done).min(8 - byte_offset as u64) as usize;

            if take == 8 {
                self.ram[index].store(0, Ordering::Relaxed);
            } else {
                self.ram[index].update(Ordering::Relaxed, Ordering::Relaxed, |raw| {
                    let mut bytes = raw.to_le_bytes();
                    bytes[byte_offset..byte_offset + take].fill(0);
                    u64::from_le_bytes(bytes)
                });
            }

            done += take as u64;
        }

        Ok(())
    }

    pub fn read_into(&self, addr: u64, dest: &mut [u8]) -> Result<(), AddrError> {
        self.check_range(addr, dest.len() as _)?;

        let mut done = 0;
        while done < dest.len() {
            let cur = addr + done as u64;
            let index = (cur / 8) as usize;
            let byte_offset = (cur % 8) as usize;
            let take = (dest.len() - done).min(8 - byte_offset);

            let bytes = self.ram[index].load(Ordering::Relaxed).to_le_bytes();
            dest[done..done + take].copy_from_slice(&bytes[byte_offset..byte_offset + take]);
            done += take;
        }

        Ok(())
    }

    pub fn atomic_read(
        &self,
        addr: u64,
        size: DataSize,
        ordering: Ordering,
    ) -> Result<u64, AddrError> {
        let slot = self.aligned_slot(addr, size)?;

        let ordering = match ordering {
            Ordering::Release => Ordering::Relaxed,
            Ordering::AcqRel => Ordering::Acquire,
            other => other,
        };

        let raw = (self.ram[slot.index].load(ordering) >> slot.shift) & slot.mask;

        // LR always sign extends
        Ok(match size {
            DataSize::Word => raw as u32 as i32 as i64 as u64,
            DataSize::DoubleWord => raw,
            _ => unreachable!(),
        })
    }

    pub fn atomic_write(
        &self,
        addr: u64,
        data: u64,
        size: DataSize,
        ordering: Ordering,
    ) -> Result<(), AddrError> {
        let slot = self.aligned_slot(addr, size)?;

        let ordering = match ordering {
            Ordering::Acquire => Ordering::Relaxed,
            Ordering::AcqRel => Ordering::Release,
            other => other,
        };

        match size {
            DataSize::DoubleWord => self.ram[slot.index].store(data, ordering),
            DataSize::Word => {
                self.ram[slot.index].update(ordering, Ordering::Relaxed, |raw| {
                    (raw & !(slot.mask << slot.shift)) | ((data & slot.mask) << slot.shift)
                });
            }
            _ => unreachable!(),
        }

        Ok(())
    }

    pub fn atomic_rmw(
        &self,
        addr: u64,
        size: DataSize,
        ordering: Ordering,
        mut op: impl FnMut(u64) -> u64,
    ) -> Result<u64, AddrError> {
        let slot = self.aligned_slot(addr, size)?;
        let fetch_order = match ordering {
            Ordering::Release => Ordering::Relaxed,
            Ordering::AcqRel => Ordering::Acquire,
            other => other,
        };

        let prev_word = self.ram[slot.index].update(ordering, fetch_order, |raw| {
            let old = (raw >> slot.shift) & slot.mask;
            let new = op(old) & slot.mask;

            (raw & !(slot.mask << slot.shift)) | (new << slot.shift)
        });

        let old = (prev_word >> slot.shift) & slot.mask;

        Ok(match size {
            DataSize::Word => (old as i32 as i64).cast_unsigned(),
            DataSize::DoubleWord => old,
            _ => unreachable!(),
        })
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn zero_extend() -> Result<(), AddrError> {
        let dm = DataMemory::new(1 << 12);

        dm.write(0, 0xffff_ffff_ffff_ffff, DataSize::Byte)?;
        let value = dm.read(0, DataSize::Byte, SignExtend::Zero)?;
        assert_eq!(value, 0xff);

        dm.write(0, 0xffff_ffff_ffff_ffff, DataSize::HalfWord)?;
        let value = dm.read(0, DataSize::HalfWord, SignExtend::Zero)?;
        assert_eq!(value, 0xffff);

        dm.write(0, 0xffff_ffff_ffff_ffff, DataSize::Word)?;
        let value = dm.read(0, DataSize::Word, SignExtend::Zero)?;
        assert_eq!(value, 0xffff_ffff);

        dm.write(0, 0xffff_ffff_ffff_ffff, DataSize::DoubleWord)?;
        let value = dm.read(0, DataSize::DoubleWord, SignExtend::Zero)?;
        assert_eq!(value, 0xffff_ffff_ffff_ffff);

        dm.write(0, 0xffff_ffff_ffff_ffff, DataSize::DoubleWord)?;
        let value = dm.read(0, DataSize::Byte, SignExtend::Zero)?;
        assert_eq!(value, 0xff);

        Ok(())
    }

    #[test]
    fn sign_extend() -> Result<(), AddrError> {
        let dm = DataMemory::new(1 << 12);

        dm.write(0, 0x80, DataSize::Byte)?;
        let value = dm.read(0, DataSize::Byte, SignExtend::Msb)?;
        assert_eq!(value, 0xffff_ffff_ffff_ff80);

        dm.write(0, 0xffff_ffff_ffff_ffff, DataSize::Byte)?;
        let value = dm.read(0, DataSize::Byte, SignExtend::Msb)?;
        assert_eq!(value, 0xffff_ffff_ffff_ffff);

        dm.write(0, 0xffff_ffff_ffff_ffff, DataSize::HalfWord)?;
        let value = dm.read(0, DataSize::HalfWord, SignExtend::Msb)?;
        assert_eq!(value, 0xffff_ffff_ffff_ffff);

        dm.write(0, 0xffff_ffff_ffff_ffff, DataSize::Word)?;
        let value = dm.read(0, DataSize::Word, SignExtend::Msb)?;
        assert_eq!(value, 0xffff_ffff_ffff_ffff);

        dm.write(0, 0xffff_ffff_ffff_ffff, DataSize::DoubleWord)?;
        let value = dm.read(0, DataSize::DoubleWord, SignExtend::Msb)?;
        assert_eq!(value, 0xffff_ffff_ffff_ffff);

        Ok(())
    }

    #[test]
    fn reinterpret() -> Result<(), AddrError> {
        let dm = DataMemory::new(1 << 12);

        dm.write(0, 1, DataSize::Byte)?;
        dm.write(1, 1, DataSize::Byte)?;
        dm.write(2, 1, DataSize::Byte)?;
        dm.write(3, 1, DataSize::Byte)?;
        let value = dm.read(0, DataSize::Word, SignExtend::Zero)?;
        assert_eq!(value, 0x01_01_01_01);

        dm.write(0, 0x01_01_01_01, DataSize::Word)?;
        let value = dm.read(0, DataSize::Byte, SignExtend::Zero)?;
        assert_eq!(value, 1);
        let value = dm.read(1, DataSize::Byte, SignExtend::Zero)?;
        assert_eq!(value, 1);
        let value = dm.read(2, DataSize::Byte, SignExtend::Zero)?;
        assert_eq!(value, 1);
        let value = dm.read(3, DataSize::Byte, SignExtend::Zero)?;
        assert_eq!(value, 1);

        Ok(())
    }

    #[test]
    fn alignment_errors() {
        let dm = DataMemory::new(1 << 12);

        // alignment does not matter for non-atomic load/store
        assert!(dm.write(1, 0, DataSize::HalfWord).is_ok());
        assert!(dm.read(1, DataSize::HalfWord, SignExtend::Zero).is_ok());
        assert!(dm.write(2, 0x1234, DataSize::HalfWord).is_ok());

        for offset in [1, 2, 3] {
            assert!(dm.write(offset, 0, DataSize::Word).is_ok());
            assert!(dm.read(offset, DataSize::Word, SignExtend::Zero).is_ok());
        }
        assert!(dm.write(4, 0x1234_5678, DataSize::Word).is_ok());

        assert!(dm.write(4, 0, DataSize::DoubleWord).is_ok());
        assert!(dm.read(4, DataSize::DoubleWord, SignExtend::Zero).is_ok());
        assert!(
            dm.write(8, 0x1234_5678_9abc_def0, DataSize::DoubleWord)
                .is_ok()
        );

        // Cannot atomic read/write byes and half-words
        for offset in [1, 2, 3] {
            assert_eq!(
                dm.atomic_write(offset, 0, DataSize::Word, Ordering::Relaxed),
                Err(AddrError::Misaligned {
                    addr: offset,
                    proper_align: 4
                })
            );
            assert_eq!(
                dm.atomic_read(offset, DataSize::Word, Ordering::Relaxed),
                Err(AddrError::Misaligned {
                    addr: offset,
                    proper_align: 4
                })
            );
        }
        assert!(
            dm.atomic_write(4, 0x1234_5678, DataSize::Word, Ordering::Relaxed)
                .is_ok()
        );

        assert_eq!(
            dm.atomic_write(4, 0, DataSize::DoubleWord, Ordering::Relaxed),
            Err(AddrError::Misaligned {
                addr: 4,
                proper_align: 8
            })
        );
        assert_eq!(
            dm.atomic_read(4, DataSize::DoubleWord, Ordering::Relaxed),
            Err(AddrError::Misaligned {
                addr: 4,
                proper_align: 8
            })
        );
        assert!(
            dm.atomic_write(
                8,
                0x1234_5678_9abc_def0,
                DataSize::DoubleWord,
                Ordering::Relaxed
            )
            .is_ok()
        );
    }

    #[test]
    fn bounds_and_overflow() {
        let dm = DataMemory::new(16);

        // Last valid address for each width
        assert!(dm.write(15, 0xaa, DataSize::Byte).is_ok());
        assert!(dm.write(14, 0xbbbb, DataSize::HalfWord).is_ok());
        assert!(dm.write(12, 0xcccc_cccc, DataSize::Word).is_ok());
        assert!(
            dm.write(8, 0xdddd_dddd_dddd_dddd, DataSize::DoubleWord)
                .is_ok()
        );

        // One step past the end of RAM
        assert_eq!(
            dm.write(16, 0, DataSize::Byte),
            Err(AddrError::OutOfRange { addr: 16 })
        );
        assert_eq!(
            dm.read(16, DataSize::Byte, SignExtend::Zero),
            Err(AddrError::OutOfRange { addr: 16 })
        );
        assert_eq!(
            dm.write(16, 0, DataSize::HalfWord),
            Err(AddrError::OutOfRange { addr: 16 })
        );
        assert_eq!(
            dm.write(16, 0, DataSize::Word),
            Err(AddrError::OutOfRange { addr: 16 })
        );
        assert_eq!(
            dm.write(16, 0, DataSize::DoubleWord),
            Err(AddrError::OutOfRange { addr: 16 })
        );

        // Address arithmetic overflow (0xffff_ffff_ffff_fffc is 4-byte aligned)
        assert_eq!(
            dm.read(u64::MAX - 3, DataSize::Word, SignExtend::Zero),
            Err(AddrError::OutOfRange { addr: u64::MAX - 3 })
        );
    }

    #[test]
    fn sign_extend_boundaries() -> Result<(), AddrError> {
        let dm = DataMemory::new(1 << 12);

        // Positive MSB=0 values must not be sign-extended
        dm.write(0, 0x7f, DataSize::Byte)?;
        assert_eq!(dm.read(0, DataSize::Byte, SignExtend::Msb)?, 0x7f);

        dm.write(0, 0x7fff, DataSize::HalfWord)?;
        assert_eq!(dm.read(0, DataSize::HalfWord, SignExtend::Msb)?, 0x7fff);

        dm.write(0, 0x7fff_ffff, DataSize::Word)?;
        assert_eq!(dm.read(0, DataSize::Word, SignExtend::Msb)?, 0x7fff_ffff);

        // Negative MSB=1 values for HalfWord and Word
        dm.write(0, 0x8000, DataSize::HalfWord)?;
        assert_eq!(
            dm.read(0, DataSize::HalfWord, SignExtend::Msb)?,
            0xffff_ffff_ffff_8000
        );

        dm.write(0, 0x8000_0000, DataSize::Word)?;
        assert_eq!(
            dm.read(0, DataSize::Word, SignExtend::Msb)?,
            0xffff_ffff_8000_0000
        );

        Ok(())
    }

    #[test]
    fn write_bytes_and_read_into_multislot() -> Result<(), AddrError> {
        let dm = DataMemory::new(32);

        // Fill all 32 bytes with a sentinel so untouched neighbors are obvious
        dm.write_bytes(0, &[0xaa; 32])?;

        // 15 bytes starting at addr 5 spans:
        // - slot 0: bytes 5..8 (partial)
        // - slot 1: bytes 8..16 (full)
        // - slot 2: bytes 16..20 (partial)
        let payload: [u8; 15] = std::array::from_fn(|i| (i as u8) + 1);
        dm.write_bytes(5, &payload)?;

        // Read back the exact unaligned span
        let mut out = [0u8; 15];
        dm.read_into(5, &mut out)?;
        assert_eq!(out, payload);

        // Verify the full middle slot matches little-endian scalar read
        let expected_mid = u64::from_le_bytes(payload[3..11].try_into().unwrap());
        assert_eq!(
            dm.read(8, DataSize::DoubleWord, SignExtend::Zero)?,
            expected_mid
        );

        // Verify bytes before (0..5) and after (20..32) were not clobbered
        let mut before = [0u8; 5];
        dm.read_into(0, &mut before)?;
        assert_eq!(before, [0xaa; 5]);

        let mut after = [0u8; 12];
        dm.read_into(20, &mut after)?;
        assert_eq!(after, [0xaa; 12]);

        Ok(())
    }

    #[test]
    fn write_bytes_single_partial_slot() -> Result<(), AddrError> {
        let dm = DataMemory::new(16);
        dm.write(0, 0x1122_3344_5566_7788, DataSize::DoubleWord)?;

        // Overwrite only bytes 2..5 inside slot 0
        dm.write_bytes(2, &[0xaa, 0xbb, 0xcc])?;

        assert_eq!(
            dm.read(0, DataSize::DoubleWord, SignExtend::Zero)?,
            0x1122_33cc_bbaa_7788
        );

        Ok(())
    }

    #[test]
    fn zero_bytes_preserves_neighbors() -> Result<(), AddrError> {
        let dm = DataMemory::new(32);
        dm.write_bytes(0, &[0xff; 32])?;

        // Multi-slot unaligned zero (slots 0, 1, 2)
        dm.zero_bytes(5, 15)?;

        let mut full = [0u8; 32];
        dm.read_into(0, &mut full)?;
        assert_eq!(&full[..5], &[0xff; 5]);
        assert_eq!(&full[5..20], &[0x00; 15]);
        assert_eq!(&full[20..], &[0xff; 12]);

        // Single partial slot inside slot 3 (bytes 26..29)
        dm.zero_bytes(26, 3)?;
        dm.read_into(24, &mut full[..8])?;
        assert_eq!(
            &full[..8],
            &[0xff, 0xff, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff]
        );

        Ok(())
    }

    #[test]
    fn bulk_ops_empty_bounds_and_no_partial_mutation() -> Result<(), AddrError> {
        let dm = DataMemory::new(16);
        dm.write_bytes(0, &[0x55; 16])?;

        // Empty operations at valid boundaries succeed
        assert!(dm.write_bytes(0, &[]).is_ok());
        assert!(dm.write_bytes(16, &[]).is_ok());
        assert!(dm.zero_bytes(16, 0).is_ok());
        assert!(dm.read_into(16, &mut []).is_ok());

        // Past the end fails even for length 0
        assert_eq!(
            dm.write_bytes(17, &[]),
            Err(AddrError::OutOfRange { addr: 17 })
        );
        assert_eq!(
            dm.zero_bytes(17, 0),
            Err(AddrError::OutOfRange { addr: 17 })
        );
        assert_eq!(
            dm.read_into(17, &mut []),
            Err(AddrError::OutOfRange { addr: 17 })
        );

        // Spanning past the end must fail without partially mutating RAM
        assert_eq!(
            dm.write_bytes(14, &[1, 2, 3, 4]),
            Err(AddrError::OutOfRange { addr: 14 })
        );
        assert_eq!(
            dm.zero_bytes(14, 4),
            Err(AddrError::OutOfRange { addr: 14 })
        );

        let mut check = [0u8; 16];
        dm.read_into(0, &mut check)?;
        assert_eq!(check, [0x55; 16]);

        // Address overflow
        assert_eq!(
            dm.write_bytes(u64::MAX - 1, &[1, 2, 3]),
            Err(AddrError::OutOfRange { addr: u64::MAX - 1 })
        );
        assert_eq!(
            dm.zero_bytes(u64::MAX - 1, 3),
            Err(AddrError::OutOfRange { addr: u64::MAX - 1 })
        );
        let mut buf = [0u8; 3];
        assert_eq!(
            dm.read_into(u64::MAX - 1, &mut buf),
            Err(AddrError::OutOfRange { addr: u64::MAX - 1 })
        );

        Ok(())
    }

    #[test]
    fn atomic_read_and_write_semantics() -> Result<(), AddrError> {
        let dm = DataMemory::new(32);

        // Two 32-bit words sharing slot 0 must not interfere, and upper 32 bits of data are ignored
        dm.atomic_write(0, 0xdead_beef_8000_0001, DataSize::Word, Ordering::Release)?;
        dm.atomic_write(4, 0xcafe_babe_7fff_fffe, DataSize::Word, Ordering::SeqCst)?;

        // RV64 lr.w sign-extends bit 31 to 64 bits
        assert_eq!(
            dm.atomic_read(0, DataSize::Word, Ordering::Acquire)?,
            0xffff_ffff_8000_0001
        );
        assert_eq!(
            dm.atomic_read(4, DataSize::Word, Ordering::Acquire)?,
            0x0000_0000_7fff_fffe
        );

        // DoubleWord roundtrip
        dm.atomic_write(
            8,
            0x0123_4567_89ab_cdef,
            DataSize::DoubleWord,
            Ordering::SeqCst,
        )?;
        assert_eq!(
            dm.atomic_read(8, DataSize::DoubleWord, Ordering::SeqCst)?,
            0x0123_4567_89ab_cdef
        );

        // Every Rust Ordering variant must normalize cleanly without panicking
        let all_orderings = [
            Ordering::Relaxed,
            Ordering::Acquire,
            Ordering::Release,
            Ordering::AcqRel,
            Ordering::SeqCst,
        ];
        for ord in all_orderings {
            dm.atomic_write(16, 0x1234_5678, DataSize::Word, ord)?;
            assert_eq!(dm.atomic_read(16, DataSize::Word, ord)?, 0x1234_5678);

            dm.atomic_write(24, 0xfeed_face_dead_beef, DataSize::DoubleWord, ord)?;
            assert_eq!(
                dm.atomic_read(24, DataSize::DoubleWord, ord)?,
                0xfeed_face_dead_beef
            );
        }

        // Alignment and bounds errors
        assert_eq!(
            dm.atomic_read(2, DataSize::Word, Ordering::Acquire),
            Err(AddrError::Misaligned {
                addr: 2,
                proper_align: 4
            })
        );
        assert_eq!(
            dm.atomic_write(4, 0, DataSize::DoubleWord, Ordering::Release),
            Err(AddrError::Misaligned {
                addr: 4,
                proper_align: 8
            })
        );
        assert_eq!(
            dm.atomic_read(32, DataSize::Word, Ordering::Acquire),
            Err(AddrError::OutOfRange { addr: 32 })
        );
        assert_eq!(
            dm.atomic_write(32, 0, DataSize::DoubleWord, Ordering::Release),
            Err(AddrError::OutOfRange { addr: 32 })
        );

        Ok(())
    }

    #[test]
    fn concurrent_adjacent_writes_no_lost_updates() -> Result<(), AddrError> {
        let dm = DataMemory::new(16);
        // Miri can't handle 20k
        let iters: u32 = if cfg!(miri) { 50 } else { 20_000 };

        std::thread::scope(|s| {
            // Thread A and Thread B hammer opposite halves of slot 0 (bytes 0..4 vs 4..8)
            // and opposite partial ranges of slot 1 (bytes 8..11 vs 12..15)
            s.spawn(|| {
                for i in 1..=iters {
                    dm.write(0, i as u64, DataSize::Word).unwrap();
                    dm.write_bytes(8, &(i.to_le_bytes()[..3])).unwrap();
                }
            });
            s.spawn(|| {
                for i in 1..=iters {
                    dm.atomic_write(4, i as u64, DataSize::Word, Ordering::Release)
                        .unwrap();
                    dm.write_bytes(12, &(i.to_le_bytes()[..3])).unwrap();
                }
            });
        });

        assert_eq!(dm.read(0, DataSize::Word, SignExtend::Zero)?, iters as u64);
        assert_eq!(dm.read(4, DataSize::Word, SignExtend::Zero)?, iters as u64);

        let expected_tail = &iters.to_le_bytes()[..3];
        let mut left = [0u8; 3];
        let mut right = [0u8; 3];
        dm.read_into(8, &mut left)?;
        dm.read_into(12, &mut right)?;
        assert_eq!(left, expected_tail);
        assert_eq!(right, expected_tail);

        Ok(())
    }
}
