use crate::Result;
use std::{collections::HashSet, fs::File, io::{BufReader, Read, Seek, SeekFrom}, path::Path};

#[derive(Debug)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: u64,
    pub elements: u64,
}

pub struct Model {
    pub architecture: String,
    pub tensors: Vec<Tensor>,
    pub alignment:u64,
    pub metadata_end:u64,
    pub file_type_pos:Option<u64>,
    pub split:bool,
}

pub fn geometry(kind: u32) -> Result<(u64,u64)> {
    Ok(match kind {
        0 => (1,4), 1 | 30 => (1,2), 2 | 20 => (32,18), 3 => (32,20),
        6 => (32,22), 7 => (32,24), 8 => (32,34), 9 => (32,36),
        10 => (256,84), 11 => (256,110), 12 => (256,144),
        13 => (256,176), 14 => (256,210), 15 => (256,292),
        16 => (256,66), 17 => (256,74), 18 => (256,98), 19 => (256,50),
        21 => (256,110), 22 => (256,82), 23 => (256,136),
        24 => (1,1), 25 => (1,2), 26 => (1,4), 27 | 28 => (1,8), 29 => (256,56), 34 => (256,54), 35 => (256,66), 42 => (64,18),
        _ => return Err(format!("unsupported GGML type {kind}").into()),
    })
}

struct Reader { f: BufReader<File>, len: u64 }
impl Reader {
    fn raw<const N: usize>(&mut self) -> Result<[u8;N]> {
        let mut a = [0;N]; self.f.read_exact(&mut a)?; Ok(a)
    }
    fn u32(&mut self) -> Result<u32> { Ok(u32::from_le_bytes(self.raw()?)) }
    fn u64(&mut self) -> Result<u64> { Ok(u64::from_le_bytes(self.raw()?)) }
    fn pos(&mut self) -> Result<u64> { Ok(self.f.stream_position()?) }
    fn skip(&mut self, n: u64) -> Result<()> {
        let end = self.pos()?.checked_add(n).ok_or("offset overflow")?;
        if end > self.len { return Err("truncated metadata".into()); }
        self.f.seek(SeekFrom::Start(end))?; Ok(())
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > 65536 || n > self.len.saturating_sub(self.pos()?) { return Err("invalid retained string length".into()); }
        let mut b = vec![0;n as usize]; self.f.read_exact(&mut b)?;
        Ok(String::from_utf8(b)?)
    }
    fn value(&mut self, kind: u32, depth: u32) -> Result<()> {
        if depth > 8 { return Err("metadata nesting limit".into()); }
        match kind {
            8 => { let n = self.u64()?; self.skip(n) }
            9 => {
                let t = self.u32()?; let n = self.u64()?;
                if let Some(w) = width(t) { return self.skip(n.checked_mul(w).ok_or("metadata overflow")?); }
                if !matches!(t,8|9) || n > 10_000_000 { return Err("unsupported or oversized metadata array".into()); }
                for _ in 0..n { self.value(t,depth+1)?; }
                Ok(())
            }
            _ => self.skip(width(kind).ok_or("unknown metadata type")?),
        }
    }
}
fn width(t: u32) -> Option<u64> {
    match t { 0|1|7 => Some(1), 2|3 => Some(2), 4..=6 => Some(4), 10..=12 => Some(8), _ => None }
}

impl Model {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path)?;
        let len = f.metadata()?.len();
        let mut r = Reader { f: BufReader::new(f), len };
        if &r.raw::<4>()? != b"GGUF" { return Err("not a GGUF file".into()); }
        if !matches!(r.u32()?,2|3) { return Err("only little endian GGUF v2/v3 supported".into()); }
        let nt = r.u64()?; let nk = r.u64()?;
        if nt > 100_000 || nk > 100_000 { return Err("header count exceeds limit".into()); }
        let mut alignment = 32u64;
        let mut architecture = String::from("unknown");
        let mut keys = HashSet::new();
        let mut file_type_pos=None;
        let mut split=false;
        for _ in 0..nk {
            let key = r.string()?;
            if !keys.insert(key.clone()) { return Err("duplicate metadata key".into()); }
            let kind = r.u32()?;
            if key.starts_with("split.") {split=true;}
            if key=="general.file_type" && kind==4 {file_type_pos=Some(r.pos()?);}
            match (key.as_str(), kind) {
                ("general.alignment",4) => alignment = r.u32()? as u64,
                ("general.architecture",8) => architecture = r.string()?,
                ("general.alignment",_) | ("general.architecture",_) => return Err("invalid metadata type".into()),
                _ => r.value(kind,0)?,
            }
        }
        if alignment == 0 || !alignment.is_power_of_two() || alignment > 1048576 { return Err("invalid alignment".into()); }
        let metadata_end=r.pos()?;
        let mut tensors = Vec::with_capacity(nt as usize);
        let mut names = HashSet::new();
        for _ in 0..nt {
            let name = r.string()?;
            if !names.insert(name.clone()) { return Err("duplicate tensor name".into()); }
            let nd = r.u32()?;
            if !(1..=4).contains(&nd) { return Err("invalid tensor dimensions".into()); }
            let mut dims = Vec::new();
            let mut elements = 1u64;
            for _ in 0..nd {
                let d = r.u64()?;
                if d == 0 { return Err("zero tensor dimension".into()); }
                elements = elements.checked_mul(d).ok_or("tensor size overflow")?;
                dims.push(d);
            }
            let kind = r.u32()?; let offset = r.u64()?;
            let (block, size) = geometry(kind)?;
            if dims[0] % block != 0 || offset % alignment != 0 { return Err(format!("invalid block or offset alignment: {name}").into()); }
            let bytes = (elements / block).checked_mul(size).ok_or("tensor byte overflow")?;
            tensors.push(Tensor { name,dims,kind,offset,bytes,elements });
        }
        let base = r.pos()?.checked_add(alignment-1).ok_or("alignment overflow")? & !(alignment-1);
        let mut ranges = Vec::new();
        for t in &mut tensors {
            t.offset = base.checked_add(t.offset).ok_or("tensor offset overflow")?;
            let end = t.offset.checked_add(t.bytes).ok_or("tensor end overflow")?;
            if end > len { return Err(format!("truncated tensor {}",t.name).into()); }
            ranges.push((t.offset,end));
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|p| p[0].1 > p[1].0) { return Err("overlapping tensors".into()); }
        Ok(Self { architecture,tensors,alignment,metadata_end,file_type_pos,split })
    }
    pub fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors.iter().find(|t| t.name == name).ok_or_else(|| format!("missing tensor {name}").into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn block_sizes() {
        assert_eq!(geometry(23).unwrap(),(256,136));
        assert_eq!(geometry(14).unwrap(),(256,210));
        assert!(geometry(999).is_err());
    }
    #[test]
    fn reads_minimal_gguf_and_rejects_truncation() {
        let mut data = b"GGUF".to_vec();
        data.extend(3u32.to_le_bytes()); data.extend(1u64.to_le_bytes()); data.extend(0u64.to_le_bytes());
        data.extend(1u64.to_le_bytes()); data.push(b'w'); data.extend(2u32.to_le_bytes());
        data.extend(32u64.to_le_bytes()); data.extend(2u64.to_le_bytes());
        data.extend(2u32.to_le_bytes()); data.extend(0u64.to_le_bytes());
        while data.len()%32 != 0 { data.push(0); }
        data.extend([0u8;36]);
        let p = std::env::temp_dir().join(format!("neurothera-gguf-{}.gguf",std::process::id()));
        std::fs::write(&p,&data).unwrap();
        let m = Model::open(&p).unwrap();
        assert_eq!(m.tensors[0].bytes,36);
        data.pop(); std::fs::write(&p,&data).unwrap();
        assert!(Model::open(&p).is_err());
        std::fs::remove_file(p).unwrap();
    }
}
