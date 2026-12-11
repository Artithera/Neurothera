use crate::{gguf::{geometry,Model,Tensor},probe::{block_dot,supported},Result};
use std::{fs::File,io::{Read,Seek,SeekFrom},path::Path,time::Instant};

fn norm(x:&[f32])->f64 { x.iter().map(|&v|(v as f64).powi(2)).sum::<f64>().sqrt() }
fn error(x:&[f32],y:&[f32])->f64 {
    let d=x.iter().zip(y).map(|(&a,&b)|(a as f64-b as f64).powi(2)).sum::<f64>().sqrt();
    let n=norm(x); if n==0. {if d==0. {0.} else {f64::INFINITY}} else {d/n}
}
fn rank(scores:&[f64])->Vec<usize> {
    let mut ids:Vec<_>=(0..scores.len()).collect();
    ids.sort_by(|&a,&b|scores[b].total_cmp(&scores[a]).then(a.cmp(&b))); ids
}
fn accum(dst:&mut [f32],src:&[f32],sign:f32) {
    for (d,s) in dst.iter_mut().zip(src) {*d+=sign*s;}
}
fn synth(h:usize,mut seed:u64)->Vec<f32> {
    (0..h).map(|_|{seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed>>40) as f32/8388608.)-1.}).collect()
}
fn activations(path:&Path,h:usize,max:usize)->Result<Vec<Vec<f32>>> {
    let f=File::open(path)?; let bytes=f.metadata()?.len();
    if bytes==0 || bytes%(h as u64*4)!=0 || bytes/(h as u64*4)>max as u64 {
        return Err(format!("activation file must contain 1..={max} complete little endian f32 vectors of width {h}").into());
    }
    let mut f=std::io::BufReader::new(f); let mut out=Vec::new();
    for _ in 0..bytes/(h as u64*4) {
        let mut v=Vec::with_capacity(h);
        for _ in 0..h {let mut b=[0;4];f.read_exact(&mut b)?;v.push(f32::from_le_bytes(b));}
        if v.iter().any(|x|!x.is_finite()) {return Err("nonfinite activation".into());}
        out.push(v);
    } Ok(out)
}
struct Packed {
    file:File, h:usize, n:usize, group:usize,
    kinds:[u32;3], stride:[usize;3], group_bytes:usize,
    offsets:[u64;3], data:Vec<u8>, physical_requests:u64, logical:u64,
    packed:Option<(File,TempPath)>,
}
impl Packed {
    fn new(path:&Path,g:&Tensor,u:&Tensor,d:&Tensor,group:usize,budget:usize)->Result<Self> {
        if [g,u,d].iter().any(|t|t.dims.len()!=2 || !supported(t.kind)) {return Err("unsupported dense FFN tensor".into());}
        let (h,n)=(g.dims[0] as usize,g.dims[1] as usize);
        if h>65536 || n>65536 || u.dims!=g.dims || d.dims!=[n as u64,h as u64] || group==0 || n%group!=0 {return Err("incompatible FFN or group shape".into());}
        let mut stride=[0;3];
        for (i,t) in [g,u,d].iter().enumerate() {
            let (b,s)=geometry(t.kind)?; let cols=if i==2 {group} else {h};
            if cols%b as usize!=0 {return Err("group must align with down tensor quantization block".into());}
            stride[i]=cols/b as usize*s as usize;
        }
        let group_bytes=(stride[0]+stride[1]).checked_mul(group).and_then(|x|x.checked_add(stride[2]*h)).ok_or("group size overflow")?;
        if group_bytes>budget {return Err("budget too small for one packed group".into());}
        Ok(Self{file:File::open(path)?,h,n,group,kinds:[g.kind,u.kind,d.kind],stride,group_bytes,
            offsets:[g.offset,u.offset,d.offset],data:vec![0;group_bytes],physical_requests:0,logical:0,packed:None})
    }
    // A reusable contiguous group buffer. Gate/up rows are contiguous in GGUF;
    // down columns are gathered once for each group. No persistent repacking claim.
    fn read_part(&mut self,id:usize,part:usize)->Result<()> {
        let a=self.stride[0]*self.group; let b=a+self.stride[1]*self.group;
        let (start,end)=match part {0=>(0,a),1=>(a,b),_=>(b,self.group_bytes)};
        if let Some((f,_))=&mut self.packed {
            f.seek(SeekFrom::Start((id*self.group_bytes+start) as u64))?;
            f.read_exact(&mut self.data[start..end])?;
            self.physical_requests+=1;
        } else if part<2 {
            self.file.seek(SeekFrom::Start(self.offsets[part]+(id*(end-start)) as u64))?;
            self.file.read_exact(&mut self.data[start..end])?;
            self.physical_requests+=1;
        } else {
            for row in 0..self.h {
                let s=self.stride[2]; let offset=self.offsets[2]+((row*(self.n/self.group)+id)*s) as u64;
                self.file.seek(SeekFrom::Start(offset))?;
                self.file.read_exact(&mut self.data[start+row*s..start+(row+1)*s])?;
                self.physical_requests+=1;
            }
        }
        self.logical+=(end-start) as u64; Ok(())
    }
    fn repack(&mut self)->Result<()> {
        use std::io::Write;
        let path=std::env::temp_dir().join(format!("neurothera-{}-{}.ntpack",std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos()));
        let guard;
        let mut f=std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path)?;
        guard=TempPath(path);
        for id in 0..self.n/self.group {
            for part in 0..3 {self.read_part(id,part)?;}
            f.write_all(&self.data)?;
        }
        f.flush()?;
        self.packed=Some((f,guard));Ok(())
    }
    fn project(&self,part:usize,x:&[f32])->Vec<f32> {
        let start=match part {0=>0,1=>self.stride[0]*self.group,_=>(self.stride[0]+self.stride[1])*self.group};
        let rows=if part==2 {self.h}else{self.group}; let stride=self.stride[part];
        let (block,bytes)=geometry(self.kinds[part]).unwrap();
        self.data[start..start+rows*stride].chunks_exact(stride).map(|row| {
            row.chunks_exact(bytes as usize).zip(x.chunks_exact(block as usize))
                .map(|(b,v)|block_dot(self.kinds[part],b,v)).sum()
        }).collect()
    }
    fn gate(&mut self,id:usize,x:&[f32])->Result<Vec<f32>> {
        self.read_part(id,0)?;
        Ok(self.project(0,x).into_iter().map(|v|v/(1.+(-v).exp())).collect())
    }
    fn activation(&mut self,id:usize,x:&[f32],gate:&[f32])->Result<Vec<f32>> {
        self.read_part(id,1)?;
        Ok(self.project(1,x).iter().zip(gate).map(|(a,b)|a*b).collect())
    }
    fn contribution(&mut self,id:usize,act:&[f32])->Result<Vec<f32>> {
        self.read_part(id,2)?; Ok(self.project(2,act))
    }
    fn sensitivity(&self)->f64 {
        // Sampled estimate of the decoded down group norm. Diagnostic only.
        let start=(self.stride[0]+self.stride[1])*self.group;
        let (block,bytes)=geometry(self.kinds[2]).unwrap();
        let mut basis=vec![0.;block as usize];let mut sum=0.;
        // Compute a cheap deterministic sample instead of decoding every basis vector.
        for row in self.data[start..].chunks_exact(self.stride[2]).step_by(16) {
            for b in row.chunks_exact(bytes as usize) {
                for i in (0..block as usize).step_by(16) {
                    basis[i]=1.;let v=block_dot(self.kinds[2],b,&basis) as f64;
                    sum+=v*v;basis[i]=0.;
                }
            }
        }
        sum.sqrt()
    }
}
struct TempPath(std::path::PathBuf);
impl Drop for TempPath {fn drop(&mut self){let _=std::fs::remove_file(&self.0);}}
struct Profile {dense:Vec<f32>,parts:Vec<Vec<f32>>,scores:[Vec<f64>;4],bytes:u64,seconds:f64}
fn profile(p:&mut Packed,x:&[f32])->Result<Profile> {
    let t=Instant::now();let before=p.logical;
    let mut dense=vec![0.;p.h];let mut parts=Vec::new();let mut scores:[Vec<f64>;4]=std::array::from_fn(|_|Vec::new());
    for id in 0..p.n/p.group {
        let g=p.gate(id,x)?;let a=p.activation(id,x,&g)?;let y=p.contribution(id,&a)?;
        if y.iter().chain(&a).chain(&g).any(|v|!v.is_finite()){return Err("nonfinite projection".into());}
        scores[0].push(norm(&g));scores[1].push(norm(&a));
        scores[2].push(norm(&a)*p.sensitivity());scores[3].push(norm(&y));
        accum(&mut dense,&y,1.);parts.push(y);
    }
    Ok(Profile{dense,parts,scores,bytes:p.logical-before,seconds:t.elapsed().as_secs_f64()})
}
fn greedy(prof:&Profile)->Vec<usize> {
    // Greedy residual reduction, not a globally optimal subset.
    let mut residual=prof.dense.clone();let mut available:Vec<_>=(0..prof.parts.len()).collect();let mut order=Vec::new();
    let sq:Vec<_>=prof.parts.iter().map(|p|norm(p).powi(2)).collect();
    while !available.is_empty() {
        let (i,_)=available.iter().enumerate().map(|(i,&id)|{
            let dot=residual.iter().zip(&prof.parts[id]).map(|(&a,&b)|a as f64*b as f64).sum::<f64>();
            (i,2.*dot-sq[id])
        }).max_by(|a,b|a.1.total_cmp(&b.1)).unwrap();
        let id=available.swap_remove(i);accum(&mut residual,&prof.parts[id],-1.);order.push(id);
    } order
}
fn subset(prof:&Profile,order:&[usize],k:usize)->Vec<f32> {
    let mut ids=order[..k].to_vec();ids.sort_unstable();let mut out=vec![0.;prof.dense.len()];
    for id in ids {accum(&mut out,&prof.parts[id],1.);}out
}
fn threshold(prof:&Profile,order:&[usize],tol:f64)->usize {
    let mut out=vec![0.;prof.dense.len()];
    for (i,&id) in order.iter().enumerate() {
        accum(&mut out,&prof.parts[id],1.);
        if error(&prof.dense,&out)<=tol{return i+1;}
    }order.len()
}
fn cosine(a:&[f32],b:&[f32])->f64 {
    let den=norm(a)*norm(b);
    if den==0. {0.} else {a.iter().zip(b).map(|(&x,&y)|x as f64*y as f64).sum::<f64>()/den}
}
fn execute(p:&mut Packed,x:&[f32],order:&[usize],k:usize,mode:usize)->Result<(Vec<f32>,u64,f64,u64)> {
    let t=Instant::now();let b=p.logical;let calls=p.physical_requests;
    let mut chosen=order[..k].to_vec();chosen.sort_unstable();
    let mut out=vec![0.;p.h];
    if mode==0 || mode==1 {
        // Gate and activation selectors must pay for the full gate / activation pass.
        // Keep only chosen intermediate vectors, then read corresponding down groups.
        for id in 0..p.n/p.group {
            let g=p.gate(id,x)?;
            if mode==1 || chosen.binary_search(&id).is_ok() {
                let a=p.activation(id,x,&g)?;
                if chosen.binary_search(&id).is_ok(){let y=p.contribution(id,&a)?;accum(&mut out,&y,1.);}
            }
        }
    } else {
        for id in chosen {let g=p.gate(id,x)?;let a=p.activation(id,x,&g)?;let y=p.contribution(id,&a)?;accum(&mut out,&y,1.);}
    }
    Ok((out,p.logical-b,t.elapsed().as_secs_f64(),p.physical_requests-calls))
}
fn online(p:&mut Packed,x:&[f32],k:usize,activation:bool)->Result<(Vec<f32>,u64,f64,u64)> {
    let t=Instant::now();let b=p.logical;let calls=p.physical_requests;
    let mut vectors=Vec::new();let mut scores=Vec::new();
    for id in 0..p.n/p.group {
        let gate=p.gate(id,x)?;
        let v=if activation {p.activation(id,x,&gate)?}else{gate};
        scores.push(norm(&v));vectors.push(v);
    }
    let mut selected=rank(&scores)[..k].to_vec();selected.sort_unstable();
    let mut out=vec![0.;p.h];
    for id in selected {
        let a=if activation {std::mem::take(&mut vectors[id])}else{p.activation(id,x,&vectors[id])?};
        let y=p.contribution(id,&a)?;accum(&mut out,&y,1.);
    }
    Ok((out,p.logical-b,t.elapsed().as_secs_f64(),p.physical_requests-calls))
}
fn report(name:&str,prof:&Profile,order:&[usize],k:usize,tol:f64) {
    let y=subset(prof,order,k);
    let n=threshold(prof,order,tol);
    println!("{name:22} error={:.6} cosine={:.6} tolerance_groups={n}/{} (offline)",error(&prof.dense,&y),cosine(&prof.dense,&y),order.len());
}
pub fn run(args:&[String])->Result<()> {
    let path=Path::new(&args[0]);let layer:u32=args[1].parse()?;let group:usize=args[2].parse()?;
    let keep:f64=args[3].parse()?;let tol:f64=args[4].parse()?;
    if !keep.is_finite() || keep<=0. || keep>1. || !tol.is_finite() || tol<0. {return Err("invalid retention or error tolerance".into());}
    if !matches!(group,32|64|128|256|512|1024){return Err("group must be 32, 64, 128, 256, 512 or 1024; quantization alignment still applies".into());}
    let mib:usize=args.get(7).map(|x|x.parse()).transpose()?.unwrap_or(64);
    if !(1..=1024).contains(&mib){return Err("budget must be 1..=1024 MiB".into());}
    let budget=mib*1048576;let m=Model::open(path)?;
    let g=m.tensor(&format!("blk.{layer}.ffn_gate.weight"))?;let u=m.tensor(&format!("blk.{layer}.ffn_up.weight"))?;let d=m.tensor(&format!("blk.{layer}.ffn_down.weight"))?;
    let mut p=Packed::new(path,g,u,d,group,budget)?;
    let count=p.n/group;
    let activation=args.get(5).filter(|s|s.as_str()!="-");
    let calibration=args.get(6).filter(|s|s.as_str()!="-");
    let eval=if let Some(s)=activation {activations(Path::new(s),p.h,64)?}else{vec![synth(p.h,42)]};
    let cal=if let Some(s)=calibration {activations(Path::new(s),p.h,64)?}else{Vec::new()};
    if eval.iter().any(|a|cal.iter().any(|b|a==b)){return Err("evaluation and calibration contain identical activation vectors".into());}
    let estimated=p.group_bytes.checked_add((count*p.h+(eval.len()+cal.len())*p.h+cal.len()*count+8*p.h+12*p.group+16*count+p.n)*8).ok_or("workspace overflow")?;
    if estimated>budget {return Err(format!("estimated research workspace {estimated} bytes exceeds {budget} byte budget").into());}
    println!("Layer {layer} | groups {count} x {group} | retained {:.3} | estimated research workspace {} bytes / {} MiB",keep,estimated,mib);
    println!("Activation source: {} | evaluation vectors {} | calibration vectors {}",if activation.is_some(){"external f32; provenance supplied by operator"}else{"synthetic seed 42"},eval.len(),cal.len());
    println!("Budget covers estimated research buffers, not process RSS, OS page cache or GPU allocation.");
    let pack_timer=Instant::now();
    p.repack()?;
    println!("Temporary packed layer: {} bytes on disk; preparation {:.4}s (separate from evaluation)",p.group_bytes*count,pack_timer.elapsed().as_secs_f64());
    let mut learned=Vec::new();
    for (i,x) in cal.iter().enumerate() {
        println!("Calibration {}/{}",i+1,cal.len());
        let prof=profile(&mut p,x)?;
        learned.push(rank(&prof.scores[3]));
    }
    let k=((count as f64*keep).ceil() as usize).clamp(1,count);
    for (i,x) in eval.iter().enumerate(){
        println!("\nEvaluation {}/{}; collecting full contribution diagnostic",i+1,eval.len());
        let prof=profile(&mut p,x)?;
        let dense_order:Vec<_>=(0..count).collect();
        let (dense,base_bytes,base_sec,_)=execute(&mut p,x,&dense_order,count,2)?;
        println!("Dense packed reference: {} bytes, {:.4}s; full profile {} bytes, {:.4}s; grouped control error {:.8}",base_bytes,base_sec,prof.bytes,prof.seconds,error(&dense,&prof.dense));
        let packed=p.packed.take();
        let (direct,_,direct_time,direct_calls)=execute(&mut p,x,&dense_order,count,2)?;
        p.packed=packed;
        println!("Direct GGUF reference: {:.4}s, {} read calls; packed/direct relative error {:.8}",direct_time,direct_calls,error(&direct,&dense));
        let orders=[rank(&prof.scores[0]),rank(&prof.scores[1]),rank(&prof.scores[2]),rank(&prof.scores[3]),greedy(&prof)];
        for (j,name) in ["gate magnitude","activation magnitude","sampled sensitivity","contribution norm","greedy residual oracle"].iter().enumerate() {
            report(name,&prof,&orders[j],k,tol);
            if j<2 {
                let (out,bytes,sec,calls)=online(&mut p,x,k,j==1)?;
                println!("  online: bytes={bytes}, time incl routing={sec:.4}s, read calls={calls}, error={:.6}",error(&dense,&out));
            }
        }
        if !learned.is_empty() {
            let t=Instant::now();
            let idx=(0..cal.len()).max_by(|&a,&b|cosine(x,&cal[a]).total_cmp(&cosine(x,&cal[b]))).unwrap();
            let select_time=t.elapsed().as_secs_f64();
            let order=&learned[idx];
            report("predictive nearest",&prof,order,k,tol);
            let (out,bytes,sec,calls)=execute(&mut p,x,order,k,2)?;
            println!("  predictive replay: bytes={bytes}, time incl routing={:.4}s, read calls={calls}, error={:.6}",sec+select_time,error(&dense,&out));
        }
    }
    println!("\nOffline tolerance counts require full reference output: not a deployable quality guarantee.");
    println!("Logical bytes and read calls are not physical disk traffic. Scalar CPU only; no VRAM or energy claims.");
    if let Some((rss,peak))=crate::memory::process_memory(){println!("Process working set: {} bytes; lifetime peak: {} bytes (excludes filesystem cache and GPU)",rss,peak);}
    Ok(())
}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn ranking_and_oracle(){
        let p=Profile{dense:vec![3.,1.],parts:vec![vec![2.,0.],vec![1.,1.]],scores:std::array::from_fn(|_|vec![]),bytes:0,seconds:0.};
        assert_eq!(rank(&[1.,4.]),vec![1,0]);
        assert_eq!(greedy(&p),vec![0,1]);assert_eq!(error(&p.dense,&subset(&p,&[0,1],2)),0.);
        assert_eq!(threshold(&p,&[0,1],0.),2);
    }
}
