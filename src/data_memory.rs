use std::sync::atomic::{AtomicU64, Ordering, fence};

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
pub enum MemoryError {
    Misaligned { value: u64, proper_align: usize },
    OutOfRange { addr: u64 },
    PermissionDenied { addr: u64 },
    InvalidRegionBounds { start: u64, end: u64 },
    OutOfMemory { requested: u64, available: u64 },
    Overlapping { addr: u64 },
}

bitflags::bitflags! {
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub struct Permissions: u8 {
        const READ = 0x1;
        const WRITE = 0x2;
        const EXECUTE = 0x4;
    }
}

#[derive(Debug)]
struct MemoryRegion {
    start: u64,
    end: u64,
    permissions: Permissions,
    memory: Option<Vec<AtomicU64>>,
}

fn get_region_end(start: u64, len: u64) -> Result<u64, MemoryError> {
    if !start.is_multiple_of(8) {
        return Err(MemoryError::Misaligned {
            value: start,
            proper_align: 8,
        });
    }
    if !len.is_multiple_of(8) {
        return Err(MemoryError::Misaligned {
            value: len,
            proper_align: 8,
        });
    }
    if len == 0 {
        return Err(MemoryError::InvalidRegionBounds { start, end: start });
    }

    start
        .checked_add(len)
        .ok_or(MemoryError::OutOfRange { addr: start })
}

impl MemoryRegion {
    fn new(start: u64, len: u64, permissions: Permissions) -> Result<Self, MemoryError> {
        let end = get_region_end(start, len)?;
        let count = usize::try_from(len / 8)
            .map_err(|_| MemoryError::InvalidRegionBounds { start, end })?;

        let memory = if permissions.is_empty() {
            None
        } else {
            Some((0..count).map(|_| AtomicU64::default()).collect())
        };

        Ok(Self {
            start,
            end,
            permissions,
            memory,
        })
    }

    fn slot(&self, addr: u64, size: DataSize) -> Result<Slot, MemoryError> {
        if !(self.start..self.end).contains(&addr) {
            return Err(MemoryError::OutOfRange { addr });
        }

        let index = ((addr - self.start) / 8) as usize;
        let shift = (((addr - self.start) % 8) * 8) as u8;
        let mask = match size {
            DataSize::Byte => 0xff,
            DataSize::HalfWord => 0xffff,
            DataSize::Word => 0xffff_ffff,
            DataSize::DoubleWord => 0xffff_ffff_ffff_ffff,
        };

        Ok(Slot { index, shift, mask })
    }

    fn aligned_slot(&self, addr: u64, size: DataSize) -> Result<Slot, MemoryError> {
        if !addr.is_multiple_of(size as _) {
            Err(MemoryError::Misaligned {
                value: addr,
                proper_align: size as _,
            })
        } else {
            self.slot(addr, size)
        }
    }

    fn check_range(&self, addr: u64, len: u64) -> Result<&[AtomicU64], MemoryError> {
        let start = addr;
        let end = start
            .checked_add(len)
            .ok_or(MemoryError::OutOfRange { addr })?;

        if start < self.start || end > self.end {
            return Err(MemoryError::OutOfRange { addr });
        }

        if len == 0 {
            return Ok(&[]);
        }

        self.memory
            .as_deref()
            .ok_or(MemoryError::PermissionDenied { addr })
    }

    fn check_aligned_access(
        &self,
        addr: u64,
        size: DataSize,
        permissions: Permissions,
    ) -> Result<(), MemoryError> {
        self.aligned_slot(addr, size)
            .and_then(|_| self.check_permissions(addr, permissions))
    }

    fn check_permissions(&self, addr: u64, permissions: Permissions) -> Result<(), MemoryError> {
        if self.permissions.contains(permissions) {
            Ok(())
        } else {
            Err(MemoryError::PermissionDenied { addr })
        }
    }

    fn write_bytes(&self, addr: u64, src: &[u8]) -> Result<(), MemoryError> {
        let memory = self.check_range(addr, src.len() as _)?;

        let mut done = 0;
        while done < src.len() {
            let cur = (addr - self.start) + done as u64;
            let index = (cur / 8) as usize;
            let byte_offset = (cur % 8) as usize;
            let take = (src.len() - done).min(8 - byte_offset);

            if take == 8 {
                let word = u64::from_le_bytes(src[done..done + 8].try_into().unwrap());
                memory[index].store(word, Ordering::Relaxed);
            } else {
                memory[index].update(Ordering::Relaxed, Ordering::Relaxed, |raw| {
                    let mut bytes = raw.to_le_bytes();
                    bytes[byte_offset..byte_offset + take].copy_from_slice(&src[done..done + take]);
                    u64::from_le_bytes(bytes)
                });
            }

            done += take;
        }

        Ok(())
    }

    fn zero_bytes(&self, addr: u64, len: u64) -> Result<(), MemoryError> {
        let memory = self.check_range(addr, len)?;

        let mut done = 0;
        while done < len {
            let cur = (addr - self.start) + done;
            let index = (cur / 8) as usize;
            let byte_offset = (cur % 8) as usize;
            let take = (len - done).min(8 - byte_offset as u64) as usize;

            if take == 8 {
                memory[index].store(0, Ordering::Relaxed);
            } else {
                memory[index].update(Ordering::Relaxed, Ordering::Relaxed, |raw| {
                    let mut bytes = raw.to_le_bytes();
                    bytes[byte_offset..byte_offset + take].fill(0);
                    u64::from_le_bytes(bytes)
                });
            }

            done += take as u64;
        }

        Ok(())
    }

    fn read_into(&self, addr: u64, dest: &mut [u8]) -> Result<(), MemoryError> {
        let memory = self.check_range(addr, dest.len() as _)?;

        let mut done = 0;
        while done < dest.len() {
            let cur = (addr - self.start) + done as u64;
            let index = (cur / 8) as usize;
            let byte_offset = (cur % 8) as usize;
            let take = (dest.len() - done).min(8 - byte_offset);

            let bytes = memory[index].load(Ordering::Relaxed).to_le_bytes();
            dest[done..done + take].copy_from_slice(&bytes[byte_offset..byte_offset + take]);
            done += take;
        }

        Ok(())
    }

    fn atomic_read(
        &self,
        addr: u64,
        size: DataSize,
        ordering: Ordering,
    ) -> Result<u64, MemoryError> {
        assert!(
            matches!(size, DataSize::Word | DataSize::DoubleWord),
            "atomic_read only supports Word and DoubleWord"
        );

        let slot = self.aligned_slot(addr, size)?;
        self.check_permissions(addr, Permissions::READ)?;
        let memory = self.check_range(addr, size as _)?;

        // RVWMO v2.0: LR.rl has no guaranteed ordering beyond relaxed; LR.aq is acquire-RCsc
        // (SeqCst load); LR.aqrl is both acquire-RCsc and release-RCsc (fence before load).
        let load_order = match ordering {
            Ordering::Relaxed | Ordering::Release => Ordering::Relaxed,
            Ordering::Acquire => Ordering::SeqCst,
            _ => {
                fence(Ordering::SeqCst);

                Ordering::SeqCst
            }
        };

        let raw = (memory[slot.index].load(load_order) >> slot.shift) & slot.mask;

        // LR.W always sign-extends bit 31 on RV64
        Ok(match size {
            DataSize::Word => raw as u32 as i32 as i64 as u64,
            DataSize::DoubleWord => raw,
            _ => unreachable!(),
        })
    }

    fn atomic_write(
        &self,
        addr: u64,
        data: u64,
        size: DataSize,
        ordering: Ordering,
    ) -> Result<(), MemoryError> {
        assert!(
            matches!(size, DataSize::Word | DataSize::DoubleWord),
            "atomic_write only supports Word and DoubleWord"
        );

        let slot = self.aligned_slot(addr, size)?;
        self.check_permissions(addr, Permissions::WRITE)?;
        let memory = self.check_range(addr, size as _)?;

        // RVWMO v2.0: SC.aq has no guaranteed ordering beyond relaxed; SC.rl is release-RCsc
        // (SeqCst store); SC.aqrl is both release-RCsc and acquire-RCsc (fence after DoubleWord
        // store, or SeqCst RMW update for Word).
        match size {
            DataSize::DoubleWord => match ordering {
                Ordering::Relaxed | Ordering::Acquire => {
                    memory[slot.index].store(data, Ordering::Relaxed);
                }
                Ordering::Release => {
                    memory[slot.index].store(data, Ordering::SeqCst);
                }
                _ => {
                    memory[slot.index].store(data, Ordering::SeqCst);

                    fence(Ordering::SeqCst);
                }
            },
            DataSize::Word => {
                let order = match ordering {
                    Ordering::Relaxed | Ordering::Acquire => Ordering::Relaxed,
                    _ => Ordering::SeqCst,
                };
                memory[slot.index].update(order, order, |raw| {
                    (raw & !(slot.mask << slot.shift)) | ((data & slot.mask) << slot.shift)
                });
            }
            _ => unreachable!(),
        }

        Ok(())
    }

    fn atomic_rmw(
        &self,
        addr: u64,
        size: DataSize,
        ordering: Ordering,
        mut op: impl FnMut(u64) -> u64,
    ) -> Result<u64, MemoryError> {
        assert!(
            matches!(size, DataSize::Word | DataSize::DoubleWord),
            "atomic_rmw only supports Word and DoubleWord"
        );

        let slot = self.aligned_slot(addr, size)?;
        self.check_permissions(addr, Permissions::READ | Permissions::WRITE)?;
        let memory = self.check_range(addr, size as _)?;

        // RVWMO v2.0: AMO.aq, AMO.rl, and AMO.aqrl all carry RCsc annotations, which require
        // SeqCst in Rust/C++20 to preserve [ppo:rcsc] ordering between RCsc operations.
        let order = match ordering {
            Ordering::Relaxed => Ordering::Relaxed,
            _ => Ordering::SeqCst,
        };

        let prev_word = memory[slot.index].update(order, order, |raw| {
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

    fn allocated_bytes(&self) -> u64 {
        if self.memory.is_some() {
            self.end - self.start
        } else {
            0
        }
    }

    fn split_off(&mut self, at: u64) -> Result<Self, MemoryError> {
        if at <= self.start || at >= self.end {
            return Err(MemoryError::OutOfRange { addr: at });
        }
        if !at.is_multiple_of(8) {
            return Err(MemoryError::Misaligned {
                value: at,
                proper_align: 8,
            });
        }

        let split_index = ((at - self.start) / 8) as usize;
        let second_mem = self.memory.as_mut().map(|m| m.split_off(split_index));

        let second_end = self.end;
        self.end = at;

        // second region
        Ok(Self {
            start: at,
            end: second_end,
            memory: second_mem,
            permissions: self.permissions,
        })
    }
}

struct Slot {
    index: usize,
    shift: u8,
    mask: u64,
}

#[derive(Debug)]
pub struct DataMemory {
    regions: Vec<MemoryRegion>,
    allocated_bytes: u64,
    max_bytes: u64,
}

impl DataMemory {
    pub fn single_region(ram_size: u64) -> Result<Self, MemoryError> {
        let aligned_size = ram_size
            .checked_next_multiple_of(8)
            .ok_or(MemoryError::Misaligned {
                value: ram_size,
                proper_align: 8,
            })?;

        let regions = if ram_size == 0 {
            Vec::new()
        } else {
            vec![MemoryRegion::new(
                0,
                aligned_size,
                Permissions::READ | Permissions::WRITE,
            )?]
        };

        let allocated_bytes = regions.iter().map(|r| r.allocated_bytes()).sum();

        Ok(Self {
            regions,
            allocated_bytes,
            max_bytes: allocated_bytes,
        })
    }

    pub fn empty(max_bytes: u64) -> Self {
        Self {
            regions: Vec::new(),
            allocated_bytes: 0,
            max_bytes,
        }
    }

    fn get_region(&self, addr: u64) -> Result<&MemoryRegion, MemoryError> {
        let partition = self.regions.partition_point(|r| r.end <= addr);

        self.regions
            .get(partition)
            .filter(|r| r.start <= addr)
            .ok_or(MemoryError::OutOfRange { addr })
    }

    fn get_regions(
        &self,
        addr: u64,
        len: u64,
        permissions: Permissions,
    ) -> Result<&[MemoryRegion], MemoryError> {
        let partition = self.regions.partition_point(|r| r.end <= addr);

        if len == 0 {
            let in_region = self.regions.get(partition).is_some_and(|r| r.start <= addr);
            let at_region_end = partition > 0 && self.regions[partition - 1].end == addr;

            return if in_region || at_region_end {
                Ok(&[])
            } else {
                Err(MemoryError::OutOfRange { addr })
            };
        }

        let potential_regions = &self.regions[partition..];

        let end = addr
            .checked_add(len)
            .ok_or(MemoryError::OutOfRange { addr })?;
        let mut cursor = addr;
        let mut index = 0usize;
        while cursor < end {
            let region = potential_regions
                .get(index)
                .ok_or(MemoryError::OutOfRange { addr })?;

            if region.start > cursor {
                return Err(MemoryError::OutOfRange { addr });
            }
            if !region.permissions.contains(permissions) {
                return Err(MemoryError::PermissionDenied { addr });
            }

            index += 1;
            cursor = region.end;
        }

        Ok(&potential_regions[..index])
    }

    pub fn check_range(
        &self,
        addr: u64,
        len: u64,
        permissions: Permissions,
    ) -> Result<(), MemoryError> {
        self.get_regions(addr, len, permissions).map(|_| ())
    }

    pub fn check_aligned_access(
        &self,
        addr: u64,
        size: DataSize,
        permissions: Permissions,
    ) -> Result<(), MemoryError> {
        self.get_region(addr)
            .and_then(|r| r.check_aligned_access(addr, size, permissions))
    }

    pub fn read(&self, addr: u64, size: DataSize, extend: SignExtend) -> Result<u64, MemoryError> {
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

    pub fn write(&self, addr: u64, data: u64, size: DataSize) -> Result<(), MemoryError> {
        let buffer = data.to_le_bytes();

        self.write_bytes(addr, &buffer[..size as usize])
    }

    pub fn write_bytes(&self, addr: u64, src: &[u8]) -> Result<(), MemoryError> {
        let regions = self.get_regions(addr, src.len() as _, Permissions::WRITE)?;

        let mut done = 0;
        for region in regions {
            let curr = addr + done as u64;
            let remaining_src = (src.len() - done) as u64;
            let take = remaining_src.min(region.end - curr) as usize;

            region.write_bytes(curr, &src[done..done + take])?;
            done += take;
        }

        Ok(())
    }

    pub fn zero_bytes(&self, addr: u64, len: u64) -> Result<(), MemoryError> {
        let regions = self.get_regions(addr, len, Permissions::WRITE)?;

        let mut done = 0;
        for region in regions {
            let curr = addr + done;
            let remaining_src = len - done;
            let take = remaining_src.min(region.end - curr);

            region.zero_bytes(curr, take)?;
            done += take;
        }

        Ok(())
    }

    pub fn read_into(&self, addr: u64, dest: &mut [u8]) -> Result<(), MemoryError> {
        let regions = self.get_regions(addr, dest.len() as _, Permissions::READ)?;

        let mut done = 0;
        for region in regions {
            let curr = addr + done as u64;
            let remaining_src = (dest.len() - done) as u64;
            let take = remaining_src.min(region.end - curr) as usize;

            region.read_into(curr, &mut dest[done..done + take])?;
            done += take;
        }

        Ok(())
    }

    pub fn atomic_read(
        &self,
        addr: u64,
        size: DataSize,
        ordering: Ordering,
    ) -> Result<u64, MemoryError> {
        self.get_region(addr)
            .and_then(|r| r.atomic_read(addr, size, ordering))
    }

    pub fn atomic_write(
        &self,
        addr: u64,
        data: u64,
        size: DataSize,
        ordering: Ordering,
    ) -> Result<(), MemoryError> {
        self.get_region(addr)
            .and_then(|r| r.atomic_write(addr, data, size, ordering))
    }

    pub fn atomic_rmw(
        &self,
        addr: u64,
        size: DataSize,
        ordering: Ordering,
        op: impl FnMut(u64) -> u64,
    ) -> Result<u64, MemoryError> {
        self.get_region(addr)
            .and_then(|r| r.atomic_rmw(addr, size, ordering, op))
    }

    fn split_at(&mut self, addr: u64) -> Result<usize, MemoryError> {
        if !addr.is_multiple_of(8) {
            return Err(MemoryError::Misaligned {
                value: addr,
                proper_align: 8,
            });
        }

        let idx = self.regions.partition_point(|r| r.end <= addr);

        if self.regions.get(idx).is_some_and(|r| r.start < addr) {
            let new_region = self.regions[idx].split_off(addr)?;
            self.regions.insert(idx + 1, new_region);

            Ok(idx + 1)
        } else {
            Ok(idx)
        }
    }

    pub fn unmap(&mut self, start: u64, len: u64) -> Result<(), MemoryError> {
        let end = get_region_end(start, len)?;
        let first = self.split_at(start)?;
        let last = self.split_at(end)?;

        let deallocated_bytes = self
            .regions
            .drain(first..last)
            .map(|r| r.allocated_bytes())
            .sum::<u64>();
        self.allocated_bytes -= deallocated_bytes;

        Ok(())
    }

    pub fn map(
        &mut self,
        start: u64,
        len: u64,
        permissions: Permissions,
    ) -> Result<(), MemoryError> {
        let end = get_region_end(start, len)?;
        let idx = self.regions.partition_point(|r| r.end <= start);

        if self.regions.get(idx).is_some_and(|r| r.start < end) {
            return Err(MemoryError::Overlapping { addr: start });
        }

        let needed = if permissions.is_empty() { 0 } else { len };
        let available = self.max_bytes - self.allocated_bytes;
        if needed > available {
            return Err(MemoryError::OutOfMemory {
                requested: needed,
                available,
            });
        }

        let new_region = MemoryRegion::new(start, len, permissions)?;
        self.regions.insert(idx, new_region);
        self.allocated_bytes += needed;

        Ok(())
    }

    pub fn map_fixed(
        &mut self,
        start: u64,
        len: u64,
        permissions: Permissions,
    ) -> Result<(), MemoryError> {
        let end = get_region_end(start, len)?;
        let idx = self.regions.partition_point(|r| r.end <= start);
        let reclaimed = self.regions[idx..]
            .iter()
            .take_while(|r| r.start < end)
            .filter(|r| r.memory.is_some())
            .map(|r| r.end.min(end) - r.start.max(start))
            .sum::<u64>();

        let needed = if permissions.is_empty() { 0 } else { len };
        let available = self.max_bytes - self.allocated_bytes + reclaimed;
        if needed > available {
            return Err(MemoryError::OutOfMemory {
                requested: needed,
                available,
            });
        }

        let new_region = MemoryRegion::new(start, len, permissions)?;
        let first = self.split_at(start)?;
        let last = self.split_at(end)?;
        let actually_reclaimed: u64 = self
            .regions
            .splice(first..last, [new_region])
            .map(|r| r.allocated_bytes())
            .sum();
        debug_assert_eq!(actually_reclaimed, reclaimed);
        self.allocated_bytes = self.allocated_bytes - reclaimed + needed;

        Ok(())
    }

    pub fn protect(
        &mut self,
        start: u64,
        len: u64,
        permissions: Permissions,
    ) -> Result<(), MemoryError> {
        let end = get_region_end(start, len)?;
        let idx = self.regions.partition_point(|r| r.end <= start);

        // verify memory is contiguous
        let mut cursor = start;
        let mut needed = 0u64;
        for region in &self.regions[idx..] {
            if region.start > cursor {
                return Err(MemoryError::OutOfRange { addr: cursor });
            }

            let overlap_end = region.end.min(end);
            if !permissions.is_empty() && region.memory.is_none() {
                needed += overlap_end - cursor;
            }
            cursor = overlap_end;
            if cursor >= end {
                break;
            }
        }

        if cursor < end {
            return Err(MemoryError::OutOfRange { addr: cursor });
        }

        // check allocation budget
        let available = self.max_bytes - self.allocated_bytes;
        if needed > available {
            return Err(MemoryError::OutOfMemory {
                requested: needed,
                available,
            });
        }
        if needed > 0 {
            let _ = usize::try_from(needed / 8)
                .map_err(|_| MemoryError::InvalidRegionBounds { start, end })?;
        }

        // split and apply permissions
        let first = self.split_at(start)?;
        let last = self.split_at(end)?;
        for region in &mut self.regions[first..last] {
            if !permissions.is_empty() && region.memory.is_none() {
                let count = ((region.end - region.start) / 8) as usize;
                region.memory = Some((0..count).map(|_| AtomicU64::default()).collect());
            }
            region.permissions = permissions;
        }
        self.allocated_bytes += needed;

        Ok(())
    }

    fn find_free_range(&self, len: u64, min_addr: u64, max_addr: u64, align: u64) -> Option<u64> {
        if len == 0 {
            return None;
        }

        let mut cursor = min_addr.checked_next_multiple_of(align)?;
        let idx = self.regions.partition_point(|r| r.end <= cursor);

        for region in &self.regions[idx..] {
            let curr = cursor.checked_add(len)?;
            if curr > max_addr {
                return None;
            }
            if curr <= region.start && curr <= max_addr {
                return Some(cursor);
            }

            cursor = cursor.max(region.end).checked_next_multiple_of(align)?;
        }

        (cursor.checked_add(len)? <= max_addr).then_some(cursor)
    }

    pub fn map_anywhere(
        &mut self,
        len: u64,
        permissions: Permissions,
        min_addr: u64,
        max_addr: u64,
        align: u64,
    ) -> Result<u64, MemoryError> {
        if !len.is_multiple_of(8) {
            return Err(MemoryError::Misaligned {
                value: len,
                proper_align: 8,
            });
        }
        if len == 0 {
            return Err(MemoryError::InvalidRegionBounds { start: 0, end: 0 });
        }
        if align == 0 || !align.is_multiple_of(8) {
            return Err(MemoryError::Misaligned {
                value: align,
                proper_align: 8,
            });
        }

        let start = self.find_free_range(len, min_addr, max_addr, align).ok_or(
            MemoryError::OutOfMemory {
                requested: len,
                available: self.max_bytes - self.allocated_bytes,
            },
        )?;
        self.map(start, len, permissions)?;

        Ok(start)
    }

    #[cfg(test)]
    pub fn set_test_regions(&mut self, regions: Vec<(u64, u64, Permissions)>) {
        self.regions = regions
            .into_iter()
            .map(|(start, size, perms)| MemoryRegion::new(start, size, perms).unwrap())
            .collect();
    }

    #[cfg(test)]
    pub fn set_permissions(&mut self, addr: u64, permissions: Permissions) {
        let idx = self.regions.partition_point(|r| r.end <= addr);
        let region = self
            .regions
            .get_mut(idx)
            .filter(|r| r.start <= addr)
            .expect("address not in any region");
        region.permissions = permissions;
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn zero_extend() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(1 << 12).unwrap();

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
    fn sign_extend() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(1 << 12).unwrap();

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
    fn reinterpret() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(1 << 12).unwrap();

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
        let dm = DataMemory::single_region(1 << 12).unwrap();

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

        // Atomic accesses require natural alignment
        for offset in [1, 2, 3] {
            assert_eq!(
                dm.atomic_write(offset, 0, DataSize::Word, Ordering::Relaxed),
                Err(MemoryError::Misaligned {
                    value: offset,
                    proper_align: 4
                })
            );
            assert_eq!(
                dm.atomic_read(offset, DataSize::Word, Ordering::Relaxed),
                Err(MemoryError::Misaligned {
                    value: offset,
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
            Err(MemoryError::Misaligned {
                value: 4,
                proper_align: 8
            })
        );
        assert_eq!(
            dm.atomic_read(4, DataSize::DoubleWord, Ordering::Relaxed),
            Err(MemoryError::Misaligned {
                value: 4,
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
        let dm = DataMemory::single_region(16).unwrap();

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
            Err(MemoryError::OutOfRange { addr: 16 })
        );
        assert_eq!(
            dm.read(16, DataSize::Byte, SignExtend::Zero),
            Err(MemoryError::OutOfRange { addr: 16 })
        );
        assert_eq!(
            dm.write(16, 0, DataSize::HalfWord),
            Err(MemoryError::OutOfRange { addr: 16 })
        );
        assert_eq!(
            dm.write(16, 0, DataSize::Word),
            Err(MemoryError::OutOfRange { addr: 16 })
        );
        assert_eq!(
            dm.write(16, 0, DataSize::DoubleWord),
            Err(MemoryError::OutOfRange { addr: 16 })
        );

        // Address arithmetic overflow (0xffff_ffff_ffff_fffc is 4-byte aligned)
        assert_eq!(
            dm.read(u64::MAX - 3, DataSize::Word, SignExtend::Zero),
            Err(MemoryError::OutOfRange { addr: u64::MAX - 3 })
        );
    }

    #[test]
    fn sign_extend_boundaries() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(1 << 12).unwrap();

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
    fn write_bytes_and_read_into_multislot() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(32).unwrap();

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
    fn write_bytes_single_partial_slot() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(16)?;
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
    fn zero_bytes_preserves_neighbors() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(32)?;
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
    fn bulk_ops_empty_bounds_and_no_partial_mutation() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(16)?;
        dm.write_bytes(0, &[0x55; 16])?;

        // Empty operations at valid boundaries succeed
        assert!(dm.write_bytes(0, &[]).is_ok());
        assert!(dm.write_bytes(16, &[]).is_ok());
        assert!(dm.zero_bytes(16, 0).is_ok());
        assert!(dm.read_into(16, &mut []).is_ok());

        // Past the end fails even for length 0
        assert_eq!(
            dm.write_bytes(17, &[]),
            Err(MemoryError::OutOfRange { addr: 17 })
        );
        assert_eq!(
            dm.zero_bytes(17, 0),
            Err(MemoryError::OutOfRange { addr: 17 })
        );
        assert_eq!(
            dm.read_into(17, &mut []),
            Err(MemoryError::OutOfRange { addr: 17 })
        );

        // Spanning past the end must fail without partially mutating RAM
        assert_eq!(
            dm.write_bytes(14, &[1, 2, 3, 4]),
            Err(MemoryError::OutOfRange { addr: 14 })
        );
        assert_eq!(
            dm.zero_bytes(14, 4),
            Err(MemoryError::OutOfRange { addr: 14 })
        );

        let mut check = [0u8; 16];
        dm.read_into(0, &mut check)?;
        assert_eq!(check, [0x55; 16]);

        // Address overflow
        assert_eq!(
            dm.write_bytes(u64::MAX - 1, &[1, 2, 3]),
            Err(MemoryError::OutOfRange { addr: u64::MAX - 1 })
        );
        assert_eq!(
            dm.zero_bytes(u64::MAX - 1, 3),
            Err(MemoryError::OutOfRange { addr: u64::MAX - 1 })
        );
        let mut buf = [0u8; 3];
        assert_eq!(
            dm.read_into(u64::MAX - 1, &mut buf),
            Err(MemoryError::OutOfRange { addr: u64::MAX - 1 })
        );

        Ok(())
    }

    #[test]
    fn atomic_read_and_write_semantics() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(32)?;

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
            Err(MemoryError::Misaligned {
                value: 2,
                proper_align: 4
            })
        );
        assert_eq!(
            dm.atomic_write(4, 0, DataSize::DoubleWord, Ordering::Release),
            Err(MemoryError::Misaligned {
                value: 4,
                proper_align: 8
            })
        );
        assert_eq!(
            dm.atomic_read(32, DataSize::Word, Ordering::Acquire),
            Err(MemoryError::OutOfRange { addr: 32 })
        );
        assert_eq!(
            dm.atomic_write(32, 0, DataSize::DoubleWord, Ordering::Release),
            Err(MemoryError::OutOfRange { addr: 32 })
        );

        Ok(())
    }

    #[test]
    fn atomic_rmw_word_double_orderings_and_errors() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(32)?;

        // Two 32-bit words sharing slot 0; upper 32 bits returned by `op` must be masked
        dm.write(0, 0x8000_0001, DataSize::Word)?;
        dm.write(4, 0x7fff_fffe, DataSize::Word)?;

        let old0 = dm.atomic_rmw(0, DataSize::Word, Ordering::AcqRel, |old| {
            assert_eq!(old, 0x8000_0001);
            0xdead_beef_0000_0000 | old.wrapping_add(1)
        })?;
        assert_eq!(old0, 0xffff_ffff_8000_0001);
        assert_eq!(dm.read(0, DataSize::Word, SignExtend::Zero)?, 0x8000_0002);
        assert_eq!(dm.read(4, DataSize::Word, SignExtend::Zero)?, 0x7fff_fffe);

        let old4 = dm.atomic_rmw(4, DataSize::Word, Ordering::SeqCst, |old| {
            assert_eq!(old, 0x7fff_fffe);
            old.wrapping_add(2)
        })?;
        assert_eq!(old4, 0x0000_0000_7fff_fffe);
        assert_eq!(dm.read(0, DataSize::Word, SignExtend::Zero)?, 0x8000_0002);
        assert_eq!(dm.read(4, DataSize::Word, SignExtend::Zero)?, 0x8000_0000);

        // DoubleWord + all Ordering variants
        dm.write(8, 10, DataSize::DoubleWord)?;
        for ord in [
            Ordering::Relaxed,
            Ordering::Acquire,
            Ordering::Release,
            Ordering::AcqRel,
            Ordering::SeqCst,
        ] {
            dm.atomic_rmw(8, DataSize::DoubleWord, ord, |v| v.wrapping_add(1))?;
            dm.atomic_rmw(16, DataSize::Word, ord, |v| v.wrapping_add(1))?;
        }
        assert_eq!(dm.read(8, DataSize::DoubleWord, SignExtend::Zero)?, 15);
        assert_eq!(dm.read(16, DataSize::Word, SignExtend::Zero)?, 5);

        // Alignment and bounds errors
        assert_eq!(
            dm.atomic_rmw(2, DataSize::Word, Ordering::Relaxed, |v| v),
            Err(MemoryError::Misaligned {
                value: 2,
                proper_align: 4
            })
        );
        assert_eq!(
            dm.atomic_rmw(4, DataSize::DoubleWord, Ordering::Relaxed, |v| v),
            Err(MemoryError::Misaligned {
                value: 4,
                proper_align: 8
            })
        );
        assert_eq!(
            dm.atomic_rmw(32, DataSize::DoubleWord, Ordering::Relaxed, |v| v),
            Err(MemoryError::OutOfRange { addr: 32 })
        );

        Ok(())
    }

    #[test]
    fn atomic_subword_panics_without_mutation() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(16)?;
        dm.write(0, 0x1122_3344_5566_7788, DataSize::DoubleWord)?;

        for size in [DataSize::Byte, DataSize::HalfWord] {
            assert!(
                std::panic::catch_unwind(|| dm.atomic_read(0, size, Ordering::Relaxed)).is_err()
            );
            assert!(
                std::panic::catch_unwind(|| dm.atomic_write(0, 0, size, Ordering::Relaxed))
                    .is_err()
            );
            assert!(
                std::panic::catch_unwind(|| dm.atomic_rmw(0, size, Ordering::Relaxed, |_| 0))
                    .is_err()
            );
        }

        assert_eq!(
            dm.read(0, DataSize::DoubleWord, SignExtend::Zero)?,
            0x1122_3344_5566_7788
        );

        Ok(())
    }

    #[test]
    fn concurrent_adjacent_writes_no_lost_updates() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(16)?;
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

    #[test]
    fn concurrent_atomic_rmw_no_lost_updates() -> Result<(), MemoryError> {
        let dm = DataMemory::single_region(16)?;
        let iters: u64 = if cfg!(miri) { 50 } else { 20_000 };

        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| {
                    for _ in 0..iters {
                        dm.atomic_rmw(0, DataSize::Word, Ordering::AcqRel, |v| v.wrapping_add(1))
                            .unwrap();
                        dm.atomic_rmw(4, DataSize::Word, Ordering::AcqRel, |v| v.wrapping_add(2))
                            .unwrap();
                        dm.atomic_rmw(8, DataSize::DoubleWord, Ordering::SeqCst, |v| {
                            v.wrapping_add(1)
                        })
                        .unwrap();
                    }
                });
            }
        });

        assert_eq!(dm.read(0, DataSize::Word, SignExtend::Zero)?, iters * 2);
        assert_eq!(dm.read(4, DataSize::Word, SignExtend::Zero)?, iters * 4);
        assert_eq!(
            dm.read(8, DataSize::DoubleWord, SignExtend::Zero)?,
            iters * 2
        );

        Ok(())
    }

    #[test]
    fn empty_data_memory_rejects_all_accesses() {
        let dm = DataMemory::single_region(0).unwrap();

        assert_eq!(
            dm.read(0, DataSize::Byte, SignExtend::Zero),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
        assert_eq!(
            dm.write(0, 1, DataSize::Byte),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
        assert_eq!(
            dm.write_bytes(0, &[]),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
        assert_eq!(
            dm.zero_bytes(0, 0),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
        assert_eq!(
            dm.read_into(0, &mut []),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
        assert_eq!(
            dm.check_range(0, 0, Permissions::READ),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
        assert_eq!(
            dm.check_range(0, 1, Permissions::READ),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
        assert_eq!(
            dm.check_aligned_access(0, DataSize::Word, Permissions::READ),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
        assert_eq!(
            dm.atomic_read(0, DataSize::Word, Ordering::Relaxed),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
        assert_eq!(
            dm.atomic_write(0, 0, DataSize::Word, Ordering::Relaxed),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
        assert_eq!(
            dm.atomic_rmw(0, DataSize::Word, Ordering::Relaxed, |v| v),
            Err(MemoryError::OutOfRange { addr: 0 })
        );
    }

    #[test]
    fn multi_region_seam_and_gap() -> Result<(), MemoryError> {
        let dm = DataMemory {
            regions: vec![
                MemoryRegion::new(0x100, 0x10, Permissions::READ | Permissions::WRITE).unwrap(),
                MemoryRegion::new(0x110, 0x10, Permissions::READ | Permissions::WRITE).unwrap(),
                // Gap at [0x120, 0x130)
                MemoryRegion::new(0x130, 0x10, Permissions::READ).unwrap(),
            ],
            allocated_bytes: 0, // dont care
            max_bytes: 0,       // dont care
        };

        // Before the first region
        assert_eq!(
            dm.check_range(0x0ff, 1, Permissions::READ),
            Err(MemoryError::OutOfRange { addr: 0x0ff })
        );
        assert_eq!(
            dm.check_range(0x0ff, 0, Permissions::READ),
            Err(MemoryError::OutOfRange { addr: 0x0ff })
        );
        assert_eq!(
            dm.check_range(0x0ff, 2, Permissions::READ),
            Err(MemoryError::OutOfRange { addr: 0x0ff })
        );
        assert_eq!(dm.check_range(0x100, 0, Permissions::READ), Ok(()));

        // Bulk + unaligned scalar ops crossing seam at 0x110
        dm.write_bytes(0x10c, &[1, 2, 3, 4, 5, 6, 7, 8])?;
        assert_eq!(
            dm.read(0x10e, DataSize::Word, SignExtend::Zero)?,
            0x0605_0403
        );

        dm.write(0x10e, 0xdead_beef, DataSize::Word)?;
        assert_eq!(
            dm.read(0x10e, DataSize::Word, SignExtend::Zero)?,
            0xdead_beef
        );
        assert_eq!(
            dm.read(0x10c, DataSize::HalfWord, SignExtend::Zero)?,
            0x0201
        );
        assert_eq!(
            dm.read(0x112, DataSize::HalfWord, SignExtend::Zero)?,
            0x0807
        );

        dm.zero_bytes(0x10d, 6)?;
        let mut out = [0u8; 8];
        dm.read_into(0x10c, &mut out)?;
        assert_eq!(out, [1, 0, 0, 0, 0, 0, 0, 8]);

        // Gap boundaries (0x120 is a valid zero-length region end, but not readable)
        assert_eq!(dm.check_range(0x120, 0, Permissions::READ), Ok(()));
        assert_eq!(
            dm.check_range(0x128, 0, Permissions::READ),
            Err(MemoryError::OutOfRange { addr: 0x128 })
        );
        assert_eq!(
            dm.read(0x120, DataSize::Byte, SignExtend::Zero),
            Err(MemoryError::OutOfRange { addr: 0x120 })
        );

        // Spanning into or out of a gap fails without partial mutation
        dm.write_bytes(0x11c, &[0xaa; 4])?;
        assert_eq!(
            dm.write_bytes(0x11c, &[0x11; 8]),
            Err(MemoryError::OutOfRange { addr: 0x11c })
        );
        assert_eq!(
            dm.zero_bytes(0x11c, 8),
            Err(MemoryError::OutOfRange { addr: 0x11c })
        );
        let mut tail = [0u8; 4];
        dm.read_into(0x11c, &mut tail)?;
        assert_eq!(tail, [0xaa; 4]);

        assert_eq!(
            dm.read_into(0x12c, &mut [0u8; 8]),
            Err(MemoryError::OutOfRange { addr: 0x12c })
        );

        Ok(())
    }

    #[test]
    fn region_permissions_and_cross_permission_failures() -> Result<(), MemoryError> {
        let rw = MemoryRegion::new(0x00, 0x10, Permissions::READ | Permissions::WRITE)?;
        let ro = MemoryRegion::new(0x10, 0x10, Permissions::READ)?;
        ro.write_bytes(0x10, &[0xde, 0xad, 0xbe, 0xef])?;
        let wo = MemoryRegion::new(0x20, 0x10, Permissions::WRITE)?;
        let none = MemoryRegion::new(0x30, 0x10, Permissions::empty())?;
        let exec = MemoryRegion::new(0x40, 0x10, Permissions::EXECUTE)?;

        let dm = DataMemory {
            regions: vec![rw, ro, wo, none, exec],
            allocated_bytes: 0, // don't care
            max_bytes: 0,       // dont care
        };

        // Read-only region
        assert_eq!(
            dm.read(0x10, DataSize::Word, SignExtend::Zero)?,
            0xefbe_adde
        );
        assert_eq!(
            dm.atomic_read(0x10, DataSize::Word, Ordering::Acquire)?,
            0xffff_ffff_efbe_adde
        );
        assert_eq!(
            dm.write(0x10, 0, DataSize::Byte),
            Err(MemoryError::PermissionDenied { addr: 0x10 })
        );
        assert_eq!(
            dm.write_bytes(0x10, &[1, 2]),
            Err(MemoryError::PermissionDenied { addr: 0x10 })
        );
        assert_eq!(
            dm.zero_bytes(0x10, 4),
            Err(MemoryError::PermissionDenied { addr: 0x10 })
        );
        assert_eq!(
            dm.atomic_write(0x10, 0, DataSize::Word, Ordering::Release),
            Err(MemoryError::PermissionDenied { addr: 0x10 })
        );
        assert_eq!(
            dm.atomic_rmw(0x10, DataSize::Word, Ordering::AcqRel, |v| v + 1),
            Err(MemoryError::PermissionDenied { addr: 0x10 })
        );
        assert_eq!(
            dm.check_aligned_access(0x10, DataSize::Word, Permissions::READ),
            Ok(())
        );
        assert_eq!(
            dm.check_aligned_access(0x10, DataSize::Word, Permissions::WRITE),
            Err(MemoryError::PermissionDenied { addr: 0x10 })
        );
        assert_eq!(
            dm.read(0x10, DataSize::Word, SignExtend::Zero)?,
            0xefbe_adde
        );

        // Write-only region
        dm.write(0x20, 0x1234_5678, DataSize::Word)?;
        dm.atomic_write(0x24, 0x42, DataSize::Word, Ordering::Release)?;
        assert_eq!(
            dm.read(0x20, DataSize::Word, SignExtend::Zero),
            Err(MemoryError::PermissionDenied { addr: 0x20 })
        );
        assert_eq!(
            dm.read_into(0x20, &mut [0u8; 4]),
            Err(MemoryError::PermissionDenied { addr: 0x20 })
        );
        assert_eq!(
            dm.atomic_read(0x24, DataSize::Word, Ordering::Acquire),
            Err(MemoryError::PermissionDenied { addr: 0x24 })
        );
        assert_eq!(
            dm.atomic_rmw(0x24, DataSize::Word, Ordering::AcqRel, |v| v + 1),
            Err(MemoryError::PermissionDenied { addr: 0x24 })
        );
        assert_eq!(
            dm.check_aligned_access(0x20, DataSize::Word, Permissions::WRITE),
            Ok(())
        );
        assert_eq!(
            dm.check_aligned_access(0x20, DataSize::Word, Permissions::READ),
            Err(MemoryError::PermissionDenied { addr: 0x20 })
        );
        let mut raw = [0u8; 8];
        dm.regions[2].read_into(0x20, &mut raw)?;
        assert_eq!(
            u32::from_le_bytes(raw[..4].try_into().unwrap()),
            0x1234_5678
        );
        assert_eq!(u32::from_le_bytes(raw[4..].try_into().unwrap()), 0x42);

        // PROT_NONE (empty permissions); zero-length check only verifies bounds
        assert_eq!(dm.check_range(0x30, 0, Permissions::READ), Ok(()));
        assert_eq!(
            dm.check_range(0x30, 1, Permissions::READ),
            Err(MemoryError::PermissionDenied { addr: 0x30 })
        );
        assert_eq!(
            dm.check_range(0x30, 1, Permissions::WRITE),
            Err(MemoryError::PermissionDenied { addr: 0x30 })
        );
        assert_eq!(
            dm.read(0x30, DataSize::Byte, SignExtend::Zero),
            Err(MemoryError::PermissionDenied { addr: 0x30 })
        );
        assert_eq!(
            dm.write(0x30, 0, DataSize::Byte),
            Err(MemoryError::PermissionDenied { addr: 0x30 })
        );

        // EXECUTE permission
        assert_eq!(dm.check_range(0x40, 8, Permissions::EXECUTE), Ok(()));
        assert_eq!(
            dm.check_range(0x00, 8, Permissions::EXECUTE),
            Err(MemoryError::PermissionDenied { addr: 0x00 })
        );

        // Crossing RW -> R fails without partial mutation
        dm.write_bytes(0x0c, &[0xaa; 4])?;
        assert_eq!(dm.check_range(0x0c, 8, Permissions::READ), Ok(()));
        assert_eq!(
            dm.check_range(0x0c, 8, Permissions::WRITE),
            Err(MemoryError::PermissionDenied { addr: 0x0c })
        );
        assert_eq!(
            dm.write_bytes(0x0c, &[0x99; 8]),
            Err(MemoryError::PermissionDenied { addr: 0x0c })
        );
        assert_eq!(
            dm.zero_bytes(0x0c, 8),
            Err(MemoryError::PermissionDenied { addr: 0x0c })
        );
        let mut kept = [0u8; 4];
        dm.read_into(0x0c, &mut kept)?;
        assert_eq!(kept, [0xaa; 4]);

        // Crossing R -> W fails without touching caller buffer
        let mut buf = [0xcc; 8];
        assert_eq!(
            dm.read_into(0x1c, &mut buf),
            Err(MemoryError::PermissionDenied { addr: 0x1c })
        );
        assert_eq!(buf, [0xcc; 8]);
        assert_eq!(
            dm.write_bytes(0x1c, &[0x77; 8]),
            Err(MemoryError::PermissionDenied { addr: 0x1c })
        );

        // Precedence: OOB beats alignment; alignment beats permission
        assert_eq!(
            dm.check_aligned_access(0x52, DataSize::Word, Permissions::WRITE),
            Err(MemoryError::OutOfRange { addr: 0x52 })
        );
        assert_eq!(
            dm.check_aligned_access(0x12, DataSize::Word, Permissions::WRITE),
            Err(MemoryError::Misaligned {
                value: 0x12,
                proper_align: 4
            })
        );

        // Atomic ops on PROT_NONE: permission denied when aligned, misaligned beats permission
        assert_eq!(
            dm.atomic_read(0x30, DataSize::Word, Ordering::Acquire),
            Err(MemoryError::PermissionDenied { addr: 0x30 })
        );
        assert_eq!(
            dm.atomic_write(0x30, 0, DataSize::Word, Ordering::Release),
            Err(MemoryError::PermissionDenied { addr: 0x30 })
        );
        assert_eq!(
            dm.atomic_rmw(0x30, DataSize::Word, Ordering::AcqRel, |v| v),
            Err(MemoryError::PermissionDenied { addr: 0x30 })
        );
        assert_eq!(
            dm.atomic_read(0x32, DataSize::Word, Ordering::Acquire),
            Err(MemoryError::Misaligned {
                value: 0x32,
                proper_align: 4
            })
        );

        // MemoryRegion::new alignment error reports the offending value
        assert_eq!(
            MemoryRegion::new(0x4, 0x10, Permissions::READ).unwrap_err(),
            MemoryError::Misaligned {
                value: 0x4,
                proper_align: 8
            }
        );
        assert_eq!(
            MemoryRegion::new(0x0, 0x4, Permissions::READ).unwrap_err(),
            MemoryError::Misaligned {
                value: 0x4,
                proper_align: 8
            }
        );

        Ok(())
    }

    #[test]
    fn split_off_and_split_at() -> Result<(), MemoryError> {
        // MemoryRegion::split_off on a backed region
        let mut region = MemoryRegion::new(0x100, 0x20, Permissions::READ | Permissions::WRITE)?;
        let payload: [u8; 32] = std::array::from_fn(|i| i as u8);
        region.write_bytes(0x100, &payload)?;

        assert_eq!(
            region.split_off(0x0f8).unwrap_err(),
            MemoryError::OutOfRange { addr: 0x0f8 }
        );
        assert_eq!(
            region.split_off(0x100).unwrap_err(),
            MemoryError::OutOfRange { addr: 0x100 }
        );
        assert_eq!(
            region.split_off(0x120).unwrap_err(),
            MemoryError::OutOfRange { addr: 0x120 }
        );
        assert_eq!(
            region.split_off(0x104).unwrap_err(),
            MemoryError::Misaligned {
                value: 0x104,
                proper_align: 8
            }
        );

        let right = region.split_off(0x110)?;
        assert_eq!(
            (region.start, region.end, region.allocated_bytes()),
            (0x100, 0x110, 0x10)
        );
        assert_eq!(
            (right.start, right.end, right.allocated_bytes()),
            (0x110, 0x120, 0x10)
        );
        assert_eq!(right.permissions, Permissions::READ | Permissions::WRITE);

        let mut left_bytes = [0u8; 16];
        let mut right_bytes = [0u8; 16];
        region.read_into(0x100, &mut left_bytes)?;
        right.read_into(0x110, &mut right_bytes)?;
        assert_eq!(left_bytes, payload[..16]);
        assert_eq!(right_bytes, payload[16..]);

        // MemoryRegion::split_off on PROT_NONE keeps both halves unbacked
        let mut none = MemoryRegion::new(0x200, 0x20, Permissions::empty())?;
        let none_right = none.split_off(0x208)?;
        assert!(none.memory.is_none());
        assert!(none_right.memory.is_none());
        assert_eq!((none.start, none.end), (0x200, 0x208));
        assert_eq!((none_right.start, none_right.end), (0x208, 0x220));

        // DataMemory::split_at on empty, boundaries, gaps, and interiors
        let mut dm = DataMemory::empty(0x100);
        assert_eq!(dm.split_at(0x100)?, 0);
        assert_eq!(
            dm.split_at(0x104),
            Err(MemoryError::Misaligned {
                value: 0x104,
                proper_align: 8
            })
        );

        dm.map(0x100, 0x20, Permissions::READ | Permissions::WRITE)?;
        dm.map(0x140, 0x20, Permissions::empty())?;

        assert_eq!(dm.split_at(0x080)?, 0); // before first
        assert_eq!(dm.split_at(0x100)?, 0); // exact start
        assert_eq!(dm.split_at(0x120)?, 1); // exact end
        assert_eq!(dm.split_at(0x130)?, 1); // unmapped gap
        assert_eq!(dm.split_at(0x200)?, 2); // past end
        assert_eq!(dm.regions.len(), 2);

        // Interior split of backed region is idempotent
        assert_eq!(dm.split_at(0x110)?, 1);
        assert_eq!(dm.regions.len(), 3);
        assert_eq!(dm.split_at(0x110)?, 1);
        assert_eq!(dm.regions.len(), 3);

        // Interior split of PROT_NONE region
        assert_eq!(dm.split_at(0x150)?, 3);
        assert_eq!(dm.regions.len(), 4);
        assert!(dm.regions[2].memory.is_none());
        assert!(dm.regions[3].memory.is_none());

        Ok(())
    }

    #[test]
    fn map_and_unmap_semantics_and_budget() -> Result<(), MemoryError> {
        let mut dm = DataMemory::empty(0x40);
        let rw = Permissions::READ | Permissions::WRITE;

        // Bounds validation on map and unmap
        for (start, len, expected) in [
            (
                0x04,
                0x10,
                MemoryError::Misaligned {
                    value: 0x04,
                    proper_align: 8,
                },
            ),
            (
                0x10,
                0x04,
                MemoryError::Misaligned {
                    value: 0x04,
                    proper_align: 8,
                },
            ),
            (
                0x10,
                0x00,
                MemoryError::InvalidRegionBounds {
                    start: 0x10,
                    end: 0x10,
                },
            ),
            (
                u64::MAX - 7,
                0x10,
                MemoryError::OutOfRange { addr: u64::MAX - 7 },
            ),
        ] {
            assert_eq!(dm.map(start, len, rw), Err(expected));
            assert_eq!(dm.unmap(start, len), Err(expected));
        }

        // Out-of-order insertion stays sorted; PROT_NONE costs 0 bytes
        dm.map(0x200, 0x20, rw)?;
        dm.map(0x100, 0x20, rw)?;
        dm.map(0x300, 0x100, Permissions::empty())?;
        assert_eq!(dm.allocated_bytes, 0x40);
        assert_eq!(
            dm.regions.iter().map(|r| r.start).collect::<Vec<_>>(),
            vec![0x100, 0x200, 0x300]
        );

        // Budget exhausted for backed mapping, but PROT_NONE still allowed
        assert_eq!(
            dm.map(0x500, 0x10, Permissions::READ),
            Err(MemoryError::OutOfMemory {
                requested: 0x10,
                available: 0
            })
        );

        // All overlap shapes fail without mutating state
        for (start, len) in [
            (0x100, 0x20), // exact
            (0x0f0, 0x18), // partial left
            (0x118, 0x18), // partial right
            (0x108, 0x08), // enclosed
            (0x0f0, 0x40), // enclosing
            (0x310, 0x10), // inside PROT_NONE
        ] {
            assert_eq!(
                dm.map(start, len, rw),
                Err(MemoryError::Overlapping { addr: start })
            );
        }
        assert_eq!(dm.regions.len(), 3);
        assert_eq!(dm.allocated_bytes, 0x40);

        // Punch a hole in the middle and verify surviving halves keep their bytes
        let payload: [u8; 32] = std::array::from_fn(|i| i as u8);
        dm.write_bytes(0x100, &payload)?;
        dm.unmap(0x108, 0x10)?;
        assert_eq!(dm.allocated_bytes, 0x30);

        let mut left = [0u8; 8];
        let mut right = [0u8; 8];
        dm.read_into(0x100, &mut left)?;
        dm.read_into(0x118, &mut right)?;
        assert_eq!(left, payload[..8]);
        assert_eq!(right, payload[24..]);
        assert_eq!(
            dm.read(0x108, DataSize::Byte, SignExtend::Zero),
            Err(MemoryError::OutOfRange { addr: 0x108 })
        );

        // Unmap spanning gap + backed region + partial PROT_NONE
        dm.unmap(0x110, 0x210)?; // [0x110, 0x320)
        assert_eq!(dm.allocated_bytes, 0x08);
        assert_eq!(
            dm.regions
                .iter()
                .map(|r| (r.start, r.end))
                .collect::<Vec<_>>(),
            vec![(0x100, 0x108), (0x320, 0x400)]
        );

        // Unmapping an already-unmapped gap is a valid no-op
        dm.unmap(0x180, 0x20)?;
        assert_eq!(dm.allocated_bytes, 0x08);

        Ok(())
    }

    #[test]
    fn map_fixed_overwrites_splits_and_budget_atomicity() -> Result<(), MemoryError> {
        let mut dm = DataMemory::empty(0x30);
        let rw = Permissions::READ | Permissions::WRITE;

        // Budget 100% full: backed [0x100, 0x110), PROT_NONE [0x110, 0x120), backed [0x120, 0x140)
        dm.map(0x100, 0x10, rw)?;
        dm.map(0x110, 0x10, Permissions::empty())?;
        dm.map(0x120, 0x20, rw)?;
        dm.write_bytes(0x100, &[0xaa; 16])?;
        dm.write_bytes(0x120, &[0xbb; 32])?;
        assert_eq!(dm.allocated_bytes, 0x30);

        // Overwrite spanning backed + PROT_NONE + backed exceeds budget: must fail atomically
        assert_eq!(
            dm.map_fixed(0x108, 0x20, rw),
            Err(MemoryError::OutOfMemory {
                requested: 0x20,
                available: 0x10
            })
        );
        assert_eq!(dm.regions.len(), 3);
        assert_eq!(dm.allocated_bytes, 0x30);
        let mut check_a = [0u8; 16];
        let mut check_b = [0u8; 32];
        dm.read_into(0x100, &mut check_a)?;
        dm.read_into(0x120, &mut check_b)?;
        assert_eq!(check_a, [0xaa; 16]);
        assert_eq!(check_b, [0xbb; 32]);

        // In-place replacement at 100% full budget (net delta 0) succeeds and splits neighbors
        dm.map_fixed(0x128, 0x10, Permissions::READ)?;
        assert_eq!(dm.allocated_bytes, 0x30);

        let mut b_left = [0u8; 8];
        let mut b_mid = [0xffu8; 16];
        let mut b_right = [0u8; 8];
        dm.read_into(0x120, &mut b_left)?;
        dm.read_into(0x128, &mut b_mid)?;
        dm.read_into(0x138, &mut b_right)?;
        assert_eq!(b_left, [0xbb; 8]);
        assert_eq!(b_mid, [0x00; 16]);
        assert_eq!(b_right, [0xbb; 8]);
        assert_eq!(
            dm.write(0x128, 1, DataSize::Byte),
            Err(MemoryError::PermissionDenied { addr: 0x128 })
        );

        // Overwriting backed + PROT_NONE + backed with PROT_NONE reclaims only backed overlap
        dm.map_fixed(0x108, 0x28, Permissions::empty())?; // [0x108, 0x130)
        assert_eq!(dm.allocated_bytes, 0x18); // [0x100,0x108) + [0x130,0x138) + [0x138,0x140)
        assert_eq!(
            dm.read(0x108, DataSize::Byte, SignExtend::Zero),
            Err(MemoryError::PermissionDenied { addr: 0x108 })
        );

        // Stamping RW inside a PROT_NONE reservation (allocator pattern)
        dm.map_fixed(0x110, 0x10, rw)?;
        assert_eq!(dm.allocated_bytes, 0x28);
        dm.write(0x110, 0xdead_beef, DataSize::Word)?;
        assert_eq!(
            dm.read(0x110, DataSize::Word, SignExtend::Zero)?,
            0xdead_beef
        );
        assert_eq!(
            dm.read(0x108, DataSize::Byte, SignExtend::Zero),
            Err(MemoryError::PermissionDenied { addr: 0x108 })
        );
        assert_eq!(
            dm.read(0x120, DataSize::Byte, SignExtend::Zero),
            Err(MemoryError::PermissionDenied { addr: 0x120 })
        );

        Ok(())
    }

    #[test]
    fn protect_permissions_lazy_allocation_and_atomicity() -> Result<(), MemoryError> {
        let mut dm = DataMemory::empty(0x30);
        let rw = Permissions::READ | Permissions::WRITE;

        // Reserve 64B PROT_NONE (0 bytes charged)
        dm.map(0x100, 0x40, Permissions::empty())?;
        assert_eq!(dm.allocated_bytes, 0);

        // Promote interior slice -> lazily allocates zeroed backing memory
        dm.protect(0x110, 0x10, rw)?;
        assert_eq!(dm.allocated_bytes, 0x10);
        assert_eq!(dm.read(0x110, DataSize::DoubleWord, SignExtend::Zero)?, 0);
        dm.write(0x110, 0x1234_5678_9abc_def0, DataSize::DoubleWord)?;
        dm.write(0x118, 0xfeed_face_cafe_babe, DataSize::DoubleWord)?;

        // Downgrade to PROT_NONE preserves backing bytes and budget
        dm.protect(0x110, 0x10, Permissions::empty())?;
        assert_eq!(dm.allocated_bytes, 0x10);
        assert_eq!(
            dm.read(0x110, DataSize::DoubleWord, SignExtend::Zero),
            Err(MemoryError::PermissionDenied { addr: 0x110 })
        );

        // Promote back to READ recovers original bytes without double-charging
        dm.protect(0x110, 0x10, Permissions::READ)?;
        assert_eq!(dm.allocated_bytes, 0x10);
        assert_eq!(
            dm.read(0x110, DataSize::DoubleWord, SignExtend::Zero)?,
            0x1234_5678_9abc_def0
        );
        assert_eq!(
            dm.read(0x118, DataSize::DoubleWord, SignExtend::Zero)?,
            0xfeed_face_cafe_babe
        );

        // Mixed unbacked + backed + unbacked span allocates only unbacked slices
        dm.protect(0x108, 0x20, rw)?; // [0x108, 0x128)
        assert_eq!(dm.allocated_bytes, 0x20);
        assert_eq!(dm.read(0x108, DataSize::DoubleWord, SignExtend::Zero)?, 0);
        assert_eq!(
            dm.read(0x110, DataSize::DoubleWord, SignExtend::Zero)?,
            0x1234_5678_9abc_def0
        );
        assert_eq!(dm.read(0x120, DataSize::DoubleWord, SignExtend::Zero)?, 0);

        // OutOfMemory fails atomically (needs 8 + 24 = 32B, only 16B left)
        assert_eq!(
            dm.protect(0x100, 0x40, Permissions::READ),
            Err(MemoryError::OutOfMemory {
                requested: 0x20,
                available: 0x10
            })
        );
        assert_eq!(dm.allocated_bytes, 0x20);
        assert_eq!(
            dm.read(0x100, DataSize::Byte, SignExtend::Zero),
            Err(MemoryError::PermissionDenied { addr: 0x100 })
        );
        dm.write(0x110, 0x42, DataSize::Byte)?; // still RW

        // Unmapped holes (before, inside, after) fail atomically
        dm.unmap(0x118, 0x08)?;
        assert_eq!(dm.allocated_bytes, 0x18);
        assert_eq!(
            dm.protect(0x110, 0x18, Permissions::EXECUTE),
            Err(MemoryError::OutOfRange { addr: 0x118 })
        );
        assert_eq!(
            dm.protect(0x0f8, 0x10, Permissions::READ),
            Err(MemoryError::OutOfRange { addr: 0x0f8 })
        );
        assert_eq!(
            dm.protect(0x138, 0x10, Permissions::READ),
            Err(MemoryError::OutOfRange { addr: 0x140 })
        );
        assert_eq!(
            dm.check_range(0x110, 8, Permissions::EXECUTE),
            Err(MemoryError::PermissionDenied { addr: 0x110 })
        );
        assert_eq!(dm.allocated_bytes, 0x18);

        Ok(())
    }

    #[test]
    fn map_anywhere_placement_alignment_and_limits() -> Result<(), MemoryError> {
        let mut dm = DataMemory::empty(0x30);
        let rw = Permissions::READ | Permissions::WRITE;

        // Parameter validation
        assert_eq!(
            dm.map_anywhere(0x04, rw, 0x1000, 0x2000, 0x10),
            Err(MemoryError::Misaligned {
                value: 0x04,
                proper_align: 8
            })
        );
        assert_eq!(
            dm.map_anywhere(0, rw, 0x1000, 0x2000, 0x10),
            Err(MemoryError::InvalidRegionBounds { start: 0, end: 0 })
        );
        assert_eq!(
            dm.map_anywhere(0x10, rw, 0x1000, 0x2000, 0),
            Err(MemoryError::Misaligned {
                value: 0,
                proper_align: 8
            })
        );
        assert_eq!(
            dm.map_anywhere(0x10, rw, 0x1000, 0x2000, 0x04),
            Err(MemoryError::Misaligned {
                value: 0x04,
                proper_align: 8
            })
        );

        // Rounds min_addr up to alignment
        let a = dm.map_anywhere(0x10, rw, 0x1004, 0x1060, 0x10)?;
        assert_eq!(a, 0x1010);

        // Barrier at [0x1030, 0x1040); fits before and in gap
        dm.map(0x1030, 0x10, Permissions::empty())?;
        assert_eq!(dm.map_anywhere(0x10, rw, 0x1000, 0x1060, 0x10)?, 0x1000);
        assert_eq!(dm.map_anywhere(0x10, rw, 0x1000, 0x1060, 0x10)?, 0x1020);
        assert_eq!(dm.allocated_bytes, 0x30);

        // Backed fails on budget; PROT_NONE still fills remaining VA window
        assert_eq!(
            dm.map_anywhere(0x10, rw, 0x1000, 0x1060, 0x10),
            Err(MemoryError::OutOfMemory {
                requested: 0x10,
                available: 0
            })
        );
        assert_eq!(
            dm.map_anywhere(0x20, Permissions::empty(), 0x1000, 0x1060, 0x10)?,
            0x1040
        );

        // VA window full even for PROT_NONE
        assert_eq!(
            dm.map_anywhere(0x10, Permissions::empty(), 0x1000, 0x1060, 0x10),
            Err(MemoryError::OutOfMemory {
                requested: 0x10,
                available: 0
            })
        );

        // Skips a gap that is too small and uses trailing space
        dm.unmap(0x1020, 0x10)?;
        assert_eq!(
            dm.map_anywhere(0x20, Permissions::empty(), 0x1000, 0x1080, 0x10)?,
            0x1060
        );

        Ok(())
    }
}
