use crate::{gguf::{geometry, Model, Tensor}, Result};
use std::{fs::File, io::{Read,Seek,SeekFrom}, path::Path, time::Instant};

const GROUP: usize = 256;
const IQ4: [f32;16] = [-127.,-104.,-83.,-65.,-49.,-35.,-22.,-10.,1.,13.,25.,38.,53.,69.,89.,113.];

pub(crate) fn half(b: &[u8]) -> f32 {
    let h = u16::from_le_bytes([b[0],b[1]]);
    let sign = if h & 0x8000 == 0 { 1.0 } else { -1.0 };
    let e = (h >> 10) & 31;
    let m = (h & 1023) as f32;
    match e {
        0 => sign * m * 2f32.powi(-24),
        31 => if m == 0.0 { sign * f32::INFINITY } else { f32::NAN },
        _ => sign * (1.0 + m/1024.0) * 2f32.powi(e as i32-15),
    }
}
pub(crate) fn supported(t: u32) -> bool { matches!(t,0|1|2|8|12|13|14|20|23|30|42) }
fn scale_min(s: &[u8], j: usize) -> (f32,f32) {
    if j < 4 { ((s[j]&63) as f32,(s[j+4]&63) as f32) }
    else { (((s[j+4]&15)|((s[j-4]>>6)<<4)) as f32,((s[j+4]>>4)|((s[j]>>6)<<4)) as f32) }
}

pub(crate) fn block_dot(kind: u32, b: &[u8], x: &[f32]) -> f32 {
    match kind {
        42 => {
            let d=half(b);
            x.iter().enumerate().map(|(i,&v)|v*((b[2+i/4]>>(2*(i%4))&3) as f32-1.)).sum::<f32>()*d
        }
        0 => f32::from_le_bytes(b.try_into().unwrap())*x[0],
        1 => half(b)*x[0],
        30 => f32::from_bits((u16::from_le_bytes([b[0],b[1]]) as u32)<<16)*x[0],
        2|20 => {
            let d = half(b);
            let val = |i: usize| if kind == 2 { i as f32-8.0 } else { IQ4[i] };
            (0..16).map(|i| val((b[i+2]&15) as usize)*x[i]+val((b[i+2]>>4) as usize)*x[i+16]).sum::<f32>()*d
        }
        8 => half(b)*x.iter().zip(&b[2..]).map(|(a,q)| *a*(*q as i8 as f32)).sum::<f32>(),
        12|13 => {
            let d = half(b); let dm = half(&b[2..]); let s = &b[4..16];
            let qoff = if kind == 12 {16} else {48};
            let mut sum = 0.0;
            for j in 0..8 {
                let (sc,mn) = scale_min(s,j);
                for i in 0..32 {
                    let byte = b[qoff+(j/2)*32+i];
                    let mut q = if j%2==0 {byte&15} else {byte>>4};
                    if kind==13 && (b[16+i] & (1u8<<j)) != 0 {q+=16;}
                    sum += (d*sc*q as f32-dm*mn)*x[j*32+i];
                }
            }
            sum
        }
        14 => {
            let d = half(&b[208..]); let mut sum = 0.0;
            for h in 0..2 {
                for i in 0..32 {
                    let l0=b[h*64+i]; let l1=b[h*64+32+i]; let hi=b[128+h*32+i];
                    let q=[(l0&15)|((hi&3)<<4),(l1&15)|(((hi>>2)&3)<<4),
                        (l0>>4)|(((hi>>4)&3)<<4),(l1>>4)|(((hi>>6)&3)<<4)];
                    for j in 0..4 {
                        let s=b[192+h*8+i/16+j*2] as i8 as f32;
                        sum+=d*s*(q[j] as f32-32.0)*x[h*128+j*32+i];
                    }
                }
            }
            sum
        }
        23 => {
            let d=half(b); let hi=u16::from_le_bytes([b[2],b[3]]); let mut sum=0.0;
            for j in 0..8 {
                let lo=(b[4+j/2]>>(4*(j%2)))&15;
                let s=(lo as u16 | (((hi>>(2*j))&3)<<4)) as f32-32.0;
                for i in 0..16 {
                    let q=b[8+j*16+i];
                    sum += d*s*(IQ4[(q&15) as usize]*x[j*32+i]+IQ4[(q>>4) as usize]*x[j*32+i+16]);
                }
            }
            sum
        }
        _ => unreachable!(),
    }
}

struct Stream { f: File, bytes: u64, buf: Vec<u8> }
impl Stream {
    fn dot(&mut self,t:&Tensor,row:usize,start:usize,x:&[f32]) -> Result<f32> {
        let (block, size)=geometry(t.kind)?;
        let (block,size)=(block as usize,size as usize);
        let cols=t.dims[0] as usize;
        if !supported(t.kind) || start%block!=0 || x.len()%block!=0 || start>cols || x.len()>cols-start || row>=t.dims[1] as usize {
            return Err("unsupported or invalid dot range".into());
        }
        let n=x.len()/block*size;
        let offset=t.offset+(row as u64*(cols/block) as u64+(start/block) as u64)*size as u64;
        self.buf.resize(n,0);
        self.f.seek(SeekFrom::Start(offset))?;
        self.f.read_exact(&mut self.buf)?;
        self.bytes+=n as u64;
        Ok(self.buf.chunks_exact(size).zip(x.chunks_exact(block)).map(|(b,v)|block_dot(t.kind,b,v)).sum())
    }
}

fn silu(x:f32)->f32 { x/(1.0+(-x).exp()) }

struct Sample { output:Vec<f32>, bytes:u64, elapsed:f64, selected:usize, scratch:usize }

fn select(gate:&[f32],keep:f64)->Vec<usize> {
    let mut scores:Vec<_>=gate.chunks_exact(GROUP).enumerate()
        .map(|(i,g)|(i,g.iter().map(|v|v*v).sum::<f32>())).collect();
    scores.sort_unstable_by(|a,b|b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let k=((scores.len() as f64*keep).ceil() as usize).clamp(1,scores.len());
    let mut groups:Vec<_>=scores[..k].iter().map(|x|x.0).collect();
    groups.sort_unstable(); groups
}

fn execute(path:&Path,g:&Tensor,u:&Tensor,d:&Tensor,x:&[f32],keep:f64)->Result<Sample> {
    let timer=Instant::now();
    let mut s=Stream{f:File::open(path)?,bytes:0,buf:Vec::new()};
    let hidden=x.len();
    let inner=g.dims[1] as usize;
    let mut gate=vec![0.;inner];
    for (i,v) in gate.iter_mut().enumerate(){*v=silu(s.dot(g,i,0,x)?);}
    if gate.iter().any(|v|!v.is_finite()){return Err("nonfinite gate".into());}
    let groups=select(&gate,keep);
    let mut act=vec![0.;inner];
    for &group in &groups {
        for i in group*GROUP..(group+1)*GROUP {act[i]=gate[i]*s.dot(u,i,0,x)?;}
    }
    let mut runs:Vec<(usize,usize)>=Vec::new();
    for &group in &groups {
        let a=group*GROUP;
        if let Some(last)=runs.last_mut() {
            if last.1==a {last.1+=GROUP;continue;}
        }
        runs.push((a,a+GROUP));
    }
    let mut output=vec![0.;hidden];
    for (i,v) in output.iter_mut().enumerate() {
        for &(a,b) in &runs {*v+=s.dot(d,i,a,&act[a..b])?;}
    }
    if output.iter().any(|v|!v.is_finite()){return Err("nonfinite output".into());}
    Ok(Sample{output,bytes:s.bytes,elapsed:timer.elapsed().as_secs_f64(),
        selected:groups.len(),scratch:s.buf.capacity()})
}

pub fn run(m:&Model,path:&Path,layer:u32,keep:f64,mut seed:u64)->Result<()> {
    if !keep.is_finite() || keep<=0.0 || keep>1.0 {return Err("keep fraction must be in (0,1]".into());}
    let g=m.tensor(&format!("blk.{layer}.ffn_gate.weight"))?;
    let u=m.tensor(&format!("blk.{layer}.ffn_up.weight"))?;
    let d=m.tensor(&format!("blk.{layer}.ffn_down.weight"))?;
    if [g,u,d].iter().any(|t|t.dims.len()!=2 || !supported(t.kind)) {
        return Err("probe requires supported two dimensional gate, up and down tensors".into());
    }
    let h=g.dims[0]; let n=g.dims[1];
    if h>65536 || n>65536 || g.dims!=u.dims || d.dims!=[n,h] || n%GROUP as u64!=0 {
        return Err("incompatible or oversized dense SwiGLU shapes".into());
    }
    let x:Vec<f32>=(0..h).map(|_|{
        seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed>>40) as f32/8388608.0)-1.0
    }).collect();
    // Warm filesystem cache and decoder separately from timed observations.
    let _=execute(path,g,u,d,&x,1.0)?;
    let a=execute(path,g,u,d,&x,1.0)?;
    let b=execute(path,g,u,d,&x,keep)?;
    let err:f64=a.output.iter().zip(&b.output).map(|(x,y)|(*x as f64-*y as f64).powi(2)).sum();
    let norm:f64=a.output.iter().map(|x|(*x as f64).powi(2)).sum();
    println!("Layer {layer}: hidden {h}, intermediate {n}, group {GROUP}");
    println!("Selected groups: {}/{}",b.selected,n/GROUP as u64);
    println!("Dense logical weight reads: {} bytes; {:.3} s; row buffer {} bytes",a.bytes,a.elapsed,a.scratch);
    println!("Sparse logical weight reads: {} bytes; {:.3} s; row buffer {} bytes",b.bytes,b.elapsed,b.scratch);
    println!("Logical weight read reduction: {:.2}%",100.0*(1.0-b.bytes as f64/a.bytes as f64));
    println!("Observed wall time ratio dense/sparse: {:.3}",a.elapsed/b.elapsed);
    if norm>0.0 {println!("Relative output L2 error: {:.6}",(err/norm).sqrt());}
    else {println!("Relative output L2 error: undefined (zero dense output norm); absolute L2: {}",err.sqrt());}
    println!("Synthetic input, isolated FFN, scalar CPU. Not a language quality, physical IO, RAM, VRAM or energy benchmark.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_and_quant() {
        assert_eq!(half(&[0,60]),1.0);
        assert_eq!(half(&[0,192]),-2.0);
        let mut b=[0u8;18]; b[1]=60; b[2..].fill(0x99);
        assert_eq!(block_dot(2,&b,&[1.;32]),32.);
        let mut b=[0u8;136]; b[1]=60; b[2]=0xaa; b[3]=0xaa; b[4..8].fill(0x11); b[8..].fill(0x88);
        assert_eq!(block_dot(23,&b,&[1.;256]),256.);
    }
    #[test]
    fn groups_are_selected_and_ordered() {
        let mut g=vec![0.;GROUP*3]; g[GROUP..GROUP*2].fill(2.); g[GROUP*2..].fill(1.);
        assert_eq!(select(&g,0.3),vec![1]);
        assert_eq!(select(&g,1.0),vec![0,1,2]);
    }
}
