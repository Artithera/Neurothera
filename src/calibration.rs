//! Read stock llama-imatrix legacy DAT activation energies.
use crate::{gguf::Tensor,Result};
use std::{collections::HashMap,fs::File,io::{BufReader,Read},path::Path};
pub struct Importance{values:HashMap<String,Vec<f32>>}
fn read_i32(r:&mut impl Read)->Result<i32>{let mut b=[0;4];r.read_exact(&mut b)?;Ok(i32::from_le_bytes(b))}
fn positive(r:&mut impl Read,max:i32)->Result<usize>{let n=read_i32(r)?;if n<=0||n>max{return Err("invalid imatrix entry length/count".into());}Ok(n as usize)}
impl Importance{
    pub fn load(path:&Path)->Result<Self>{
        let f=File::open(path)?;
        if f.metadata()?.len()>256*1024*1024{return Err("importance file exceeds 256 MiB".into());}
        let mut r=BufReader::new(f);let count=positive(&mut r,100_000)?;
        let mut values=HashMap::new();let mut total=0usize;
        for _ in 0..count{
            let n=positive(&mut r,65536)?;let mut name=vec![0;n];r.read_exact(&mut name)?;
            let name=String::from_utf8(name)?;let calls=positive(&mut r,i32::MAX)?;
            let size=positive(&mut r,1_000_000)?;
            total=total.checked_add(size).ok_or("importance overflow")?;
            if total>32_000_000{return Err("importance data exceeds 128 MiB".into());}
            let mut v=Vec::with_capacity(size);
            for _ in 0..size{let mut b=[0;4];r.read_exact(&mut b)?;let x=f32::from_le_bytes(b);
                if !x.is_finite()||x<0.{return Err(format!("invalid activation energy: {name}").into());}v.push(x/calls as f32);}
            let mean=v.iter().map(|&x|x as f64).sum::<f64>()/size as f64;
            if mean>0.{for x in &mut v{*x=((*x as f64/mean).clamp(0.01,100.)) as f32;}}
            else {continue;}
            if values.insert(name,v).is_some(){return Err("duplicate imatrix tensor".into());}
        }
        // Legacy trailing dataset metadata is intentionally ignored.
        Ok(Self{values})
    }
    pub fn require(&self,t:&Tensor)->Result<&[f32]>{
        let v=self.values.get(&t.name).ok_or_else(||format!("missing calibration for {}",t.name))?;
        if v.len()!=t.dims[0] as usize{return Err(format!("calibration width mismatch for {}",t.name).into());}
        Ok(v)
    }
}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn reads_energy(){
        let p=std::env::temp_dir().join(format!("neurothera-imatrix-{}.dat",std::process::id()));
        let mut b=Vec::new();b.extend(1i32.to_le_bytes());b.extend(1i32.to_le_bytes());b.push(b'w');b.extend(2i32.to_le_bytes());b.extend(2i32.to_le_bytes());b.extend(2f32.to_le_bytes());b.extend(6f32.to_le_bytes());
        std::fs::write(&p,b).unwrap();let im=Importance::load(&p).unwrap();assert_eq!(im.values["w"],vec![0.5,1.5]);std::fs::remove_file(p).unwrap();
    }
}
