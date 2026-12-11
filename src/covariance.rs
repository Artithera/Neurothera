//! Optional blockwise activation Gram matrices and coordinate reconstruction.
use crate::{gguf::Tensor,Result};
use std::{fs::File,io::{BufReader,Read},path::Path};
const B:usize=64;
pub struct Covariance{blocks:Vec<Box<[f32;B*B]>>}
impl Covariance{
    pub fn load(dir:&Path,t:&Tensor)->Result<Self>{
        if !t.name.bytes().all(|c|c.is_ascii_alphanumeric()||b"._-".contains(&c)){
            return Err("unsafe activation tensor name".into());
        }
        let width=t.dims[0] as usize;
        if width==0||width%B!=0||width>65536{return Err("invalid covariance width".into());}
        let f=File::open(dir.join(format!("{}.f32",t.name)))?;
        let len=f.metadata()?.len();
        let bytes=width as u64*4;
        if len%bytes!=0||!(8..=512).contains(&(len/bytes)){
            return Err(format!("{} requires 8..=512 complete f32 calibration vectors",t.name).into());
        }
        let n=(len/bytes) as usize;
        let mut blocks:Vec<_>=(0..width/B).map(|_|Box::new([0.;B*B])).collect();
        let mut f=BufReader::new(f);let mut raw=vec![0;width*4];let mut x=vec![0.;width];
        for _ in 0..n{
            f.read_exact(&mut raw)?;
            for (a,b) in x.iter_mut().zip(raw.chunks_exact(4)){*a=f32::from_le_bytes(b.try_into().unwrap());}
            if x.iter().any(|v|!v.is_finite()||v.abs()>1e12){return Err("invalid calibration activation".into());}
            for (h,v) in blocks.iter_mut().zip(x.chunks_exact(B)){
                for i in 0..B{for j in 0..=i{h[i*B+j]+=v[i]*v[j]/n as f32;}}
            }
        }
        let mean=blocks.iter().map(|h|(0..B).map(|i|h[i*B+i] as f64).sum::<f64>()).sum::<f64>()/width as f64;
        if !mean.is_finite()||mean<=0.{return Err("empty or invalid activation covariance".into());}
        for h in &mut blocks{
            for i in 0..B{
                for j in 0..=i{
                    let v=(h[i*B+j] as f64/mean) as f32;
                    if !v.is_finite(){return Err("nonfinite Gram entry".into());}
                    h[i*B+j]=v;h[j*B+i]=v;
                }
                h[i*B+i]+=0.01; // damped positive diagonal
            }
        }
        Ok(Self{blocks})
    }
    pub fn block(&self,column:usize)->&[f32;B*B]{&self.blocks[column/B]}
}
pub fn gram_mul(h:&[f32;B*B],x:&[f32;B])->[f32;B]{
    std::array::from_fn(|i|h[i*B..(i+1)*B].iter().zip(x).map(|(a,b)|a*b).sum())
}
pub fn dot(a:&[f32;B],b:&[f32;B])->f64{a.iter().zip(b).map(|(&a,&b)|a as f64*b as f64).sum()}
pub fn loss(h:&[f32;B*B],x:&[f32;B])->f64{dot(x,&gram_mul(h,x)).max(0.)}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn gram(){let mut h=[0.;B*B];for i in 0..B{h[i*B+i]=2.;}assert_eq!(loss(&h,&[1.;B]),128.);}
}
