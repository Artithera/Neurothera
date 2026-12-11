//! Offline strict ternary conversion into the upstream GGML Q2_0 layout.
//! All transformed weights are FP16 scale times {-1,0,1}; code 3 is never emitted.
use crate::{gguf::{geometry,Model,Tensor},probe::half,Result};
use std::{fs::{File,OpenOptions},io::{BufReader,BufWriter,Read,Write,Seek,SeekFrom},path::{Path,PathBuf},time::Instant};

const Q2:u32=42;
const IQ4:[f32;16]=[-127.,-104.,-83.,-65.,-49.,-35.,-22.,-10.,1.,13.,25.,38.,53.,69.,89.,113.];

fn decode(kind:u32,b:&[u8],out:&mut [f32]){
    match kind {
        0=>out[0]=f32::from_le_bytes(b.try_into().unwrap()),
        1=>out[0]=half(b),
        30=>out[0]=f32::from_bits((u16::from_le_bytes([b[0],b[1]]) as u32)<<16),
        23=>{
            let d=half(b);let hi=u16::from_le_bytes([b[2],b[3]]);
            for j in 0..8{
                let lo=(b[4+j/2]>>(4*(j%2)))&15;
                let s=d*((lo as u16|(((hi>>(2*j))&3)<<4)) as f32-32.);
                for i in 0..16{
                    let q=b[8+j*16+i];
                    out[j*32+i]=s*IQ4[(q&15) as usize];
                    out[j*32+i+16]=s*IQ4[(q>>4) as usize];
                }
            }
        }
        13=>{
            let d=half(b);let dm=half(&b[2..]);let s=&b[4..16];
            for j in 0..8{
                let (sc,mn)=if j<4{(s[j]&63,s[j+4]&63)}
                    else{((s[j+4]&15)|((s[j-4]>>6)<<4),(s[j+4]>>4)|((s[j]>>6)<<4))};
                for i in 0..32{
                    let v=b[48+(j/2)*32+i];let mut q=if j%2==0{v&15}else{v>>4};
                    if b[16+i]&(1<<j)!=0{q+=16;}
                    out[j*32+i]=d*sc as f32*q as f32-dm*mn as f32;
                }
            }
        }
        _=>unreachable!()
    }
}

// Positive finite F32 -> nearest positive F16 (ties to even).
fn to_half(x:f32)->u16{
    if x<=0.{return 0;}
    let bits=x.to_bits();let exp=((bits>>23)&255) as i32-127+15;
    let mant=bits&0x7fffff;
    if exp>=31{return 0x7bff;}
    if exp<=0{
        if exp < -10{return 0;}
        let v=mant|0x800000;let shift=(14-exp) as u32;
        let rounded=(v+((1<<(shift-1))-1)+((v>>shift)&1))>>shift;
        return rounded as u16;
    }
    let r=mant+0xfff+((mant>>13)&1);
    (((exp as u32)<<10)+(r>>13)).min(0x7bff) as u16
}
fn fit(x:&[f32])->([u8;18],f64,f64,usize){
    // Alternating nearest ternary code assignment and least squares scale.
    // Two initial scales reduce sensitivity to outliers. This minimizes local
    // weight reconstruction error, not activation or language loss.
    let mut abs=[0.;64];
    let mut total=0f32;let mut max=0f32;let mut norm=0f64;
    for (i,&w) in x.iter().enumerate(){let a=w.abs();abs[i]=a;total+=a;max=max.max(a);norm+=(w as f64).powi(2);}
    let mut best=f64::INFINITY;let mut scale=0u16;
    for initial in [total/64.,max]{
        let mut s=initial;
        for _ in 0..4{
            let mut sum=0.;let mut count=0u32;
            for &a in &abs{if a>s*0.5{sum+=a;count+=1;}}
            if count==0{break;}s=sum/count as f32;
        }
        let h=to_half(s);let actual=half(&h.to_le_bytes());
        let err: f64=abs.iter().map(|&a|{
            let v=if a>actual*0.5{a-actual}else{a};(v as f64).powi(2)
        }).sum();
        if err<best{best=err;scale=h;}
    }
    let s=half(&scale.to_le_bytes());
    let mut b=[0u8;18];b[..2].copy_from_slice(&scale.to_le_bytes());
    let mut zeros=0;
    for (i,&v) in x.iter().enumerate(){
        let q=if s==0. || abs[i]<=s*0.5{zeros+=1;1}else if v<0.{0}else{2};
        b[2+i/4]|=q<<(2*(i%4));
    }
    (b,best,norm,zeros)
}
fn selected(t:&Tensor,scope:&str)->bool{
    if t.dims.len()!=2 || t.dims[0]%64!=0 || !matches!(t.kind,0|1|13|23|30){return false;}
    let ffn=[".ffn_gate.weight",".ffn_up.weight",".ffn_down.weight"].iter().any(|s|t.name.ends_with(s));
    match scope{
        "ffn"=>ffn,
        // Preserve embeddings, output, recurrent state and unquantized tensors.
        "wide"=>ffn || (matches!(t.kind,13|23) && t.name.starts_with("blk.") && !t.name.contains("ssm") && !t.name.contains("norm") && !t.name.contains("nextn")),
        // Explicit aggressive experiment: include eligible embedding/output and recurrent matrices.
        "all"=>true,
        _=>false
    }
}
fn align(x:u64,a:u64)->Result<u64>{Ok(x.checked_add(a-1).ok_or("alignment overflow")?&!(a-1))}
fn zeros(w:&mut impl Write,n:u64)->Result<()>{
    let buf=[0u8;4096];let mut left=n;
    while left>0{let k=left.min(buf.len() as u64) as usize;w.write_all(&buf[..k])?;left-=k as u64;}
    Ok(())
}
fn copy_n(r:&mut impl Read,w:&mut impl Write,n:u64)->Result<()>{
    if std::io::copy(&mut r.take(n),w)?!=n{return Err("truncated source".into());}Ok(())
}
struct Cleanup{path:PathBuf,keep:bool}
impl Drop for Cleanup{fn drop(&mut self){if !self.keep{let _=std::fs::remove_file(&self.path);}}}
fn quantize(r:&mut impl Read,w:&mut impl Write,t:&Tensor)->Result<(f64,f64,u64)>{
    let (block,bytes)=geometry(t.kind)?;
    let chunk_weights=65536u64;
    let mut left=t.elements;
    let mut es=0.;let mut ns=0.;let mut zs=0u64;
    let workers=std::thread::available_parallelism().map(|n|n.get()).unwrap_or(1).min(8);
    // Larger independent batches amortize thread startup; total decoded workspace is bounded.
    let chunk_weights=chunk_weights*64;
    let mut raw=Vec::new();let mut decoded=Vec::new();let mut encoded=Vec::new();
    while left>0{
        let count=left.min(chunk_weights);
        raw.resize((count/block*bytes) as usize,0);r.read_exact(&mut raw)?;
        decoded.resize(count as usize,0.);
        for (b,x) in raw.chunks_exact(bytes as usize).zip(decoded.chunks_exact_mut(block as usize)){decode(t.kind,b,x);}
        if decoded.iter().any(|v|!v.is_finite()){return Err(format!("nonfinite source weights in {}",t.name).into());}
        let groups=count as usize/64;
        encoded.resize(groups*18,0);
        let stride=groups.div_ceil(workers);
        let stats=std::thread::scope(|scope|{
            let handles:Vec<_>=decoded.chunks(stride*64).zip(encoded.chunks_mut(stride*18)).map(|(xs,ys)|scope.spawn(move||{
                let mut e=0.;let mut n=0.;let mut z=0u64;
                for (x,y) in xs.chunks_exact(64).zip(ys.chunks_exact_mut(18)){
                    let (b,ee,nn,zz)=fit(x);y.copy_from_slice(&b);e+=ee;n+=nn;z+=zz as u64;
                }(e,n,z)
            })).collect();
            handles.into_iter().map(|h|h.join().expect("quantization worker panicked")).collect::<Vec<_>>()
        });
        for (e,n,z) in stats{es+=e;ns+=n;zs+=z;}
        w.write_all(&encoded)?;left-=count;
    }
    Ok((es,ns,zs))
}
pub fn convert(input:&Path,output:&Path,scope:&str)->Result<()>{
    if !matches!(scope,"ffn"|"wide"|"all"){return Err("scope must be ffn, wide or all".into());}
    let m=Model::open(input)?;
    if m.split{return Err("split GGUF is not supported".into());}
    if m.architecture!="qwen35"{return Err("initial exporter is restricted to qwen35".into());}
    let types:Vec<u32>=m.tensors.iter().map(|t|if selected(t,scope){Q2}else{t.kind}).collect();
    let n=types.iter().zip(&m.tensors).filter(|(k,t)|**k!=t.kind).count();
    if n==0{return Err("no eligible tensors".into());}
    let mut offset=0;let mut layout=Vec::new();let mut old=0u64;let mut new=0u64;
    for (t,&kind) in m.tensors.iter().zip(&types){
        let (block,size)=geometry(kind)?;
        let bytes=(t.elements/block).checked_mul(size).ok_or("tensor size overflow")?;
        offset=align(offset,m.alignment)?;layout.push((offset,bytes));
        offset=offset.checked_add(bytes).ok_or("file size overflow")?;
        old=old.checked_add(t.bytes).ok_or("payload overflow")?;new=new.checked_add(bytes).ok_or("payload overflow")?;
    }
    println!("Strict ternary Q2_0 | scope {scope} | {n}/{} tensors selected",m.tensors.len());
    println!("Encoded payload: {:.3} -> {:.3} GiB ({:.2}% reduction)",old as f64/1073741824.,new as f64/1073741824.,100.*(1.-new as f64/old as f64));
    println!("Experimental weight-only requantization; capability retention is unverified.");
    let mut src=BufReader::new(File::open(input)?);
    // Reserve destination exclusively; never overwrite any existing file, including source.
    let mut guard=Cleanup{path:output.to_owned(),keep:true};
    let out=OpenOptions::new().write(true).create_new(true).open(output)?;
    guard.keep=false;
    let mut dst=BufWriter::new(out);
    // Copy metadata verbatim except obsolete global file_type hint. Tensor types are authoritative.
    if let Some(pos)=m.file_type_pos{
        copy_n(&mut src,&mut dst,pos)?;
        dst.write_all(&41u32.to_le_bytes())?;
        src.seek(SeekFrom::Start(pos+4))?;
        copy_n(&mut src,&mut dst,m.metadata_end-pos-4)?;
    }else{copy_n(&mut src,&mut dst,m.metadata_end)?;}
    for ((t,&kind),&(at,_)) in m.tensors.iter().zip(&types).zip(&layout){
        dst.write_all(&(t.name.len() as u64).to_le_bytes())?;dst.write_all(t.name.as_bytes())?;
        dst.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        for d in &t.dims{dst.write_all(&d.to_le_bytes())?;}
        dst.write_all(&kind.to_le_bytes())?;dst.write_all(&at.to_le_bytes())?;
    }
    let pos=dst.stream_position()?;let base=align(pos,m.alignment)?;zeros(&mut dst,base-pos)?;
    let start=Instant::now();let mut cursor=0;let mut converted=0;
    for (i,((t,&kind),&(at,bytes))) in m.tensors.iter().zip(&types).zip(&layout).enumerate(){
        zeros(&mut dst,at-cursor)?;src.seek(SeekFrom::Start(t.offset))?;
        if kind==t.kind{copy_n(&mut src,&mut dst,t.bytes)?;}else{
            let (e,n,z)=quantize(&mut src,&mut dst,t)?;converted+=1;
            println!("[{converted}/{n_t}] tensor {}/{} {}: relative weight L2 {:.6}; zero codes {:.1}%; elapsed {:.1}s",i+1,m.tensors.len(),t.name,if n>0.{(e/n).sqrt()}else{0.},100.*z as f64/t.elements as f64,start.elapsed().as_secs_f64(),n_t=types.iter().zip(&m.tensors).filter(|(k,t)|**k!=t.kind).count());
        }
        cursor=at+bytes;
    }
    dst.flush()?;dst.get_ref().sync_all()?;drop(dst);
    let check=Model::open(output)?;
    if check.architecture!=m.architecture || check.tensors.len()!=m.tensors.len() ||
        check.tensors.iter().zip(&m.tensors).zip(&types).any(|((a,b),k)|a.name!=b.name||a.dims!=b.dims||a.kind!=*k){
        return Err("exported tensor directory mismatch".into());
    }
    guard.keep=true;
    println!("Saved {} in {:.1}s. GGUF directory verified; test with stock llama.cpp before use.",output.display(),start.elapsed().as_secs_f64());
    Ok(())
}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn strict_codes_and_exact_ternary(){
        let x:Vec<_>=(0..64).map(|i|match i%3{0=>-0.5,1=>0.,_=>0.5}).collect();
        let (b,e,_,z)=fit(&x);assert_eq!(e,0.);assert_eq!(z,21);
        let s=half(&b[..2]);assert_eq!(s,0.5);
        for (i,&v) in x.iter().enumerate(){let q=b[2+i/4]>>(2*(i%4))&3;assert!(q<3);assert_eq!((q as f32-1.)*s,v);}
        let (b,_,_,z)=fit(&[0.;64]);assert_eq!(z,64);assert!(b[2..].iter().all(|&v|v==0x55));
    }
    #[test]fn half_roundtrip(){for v in [0.,0.00001,0.125,0.5,1.,10.,65504.]{let a=half(&to_half(v).to_le_bytes());assert!((a-v).abs()<=v*0.001+0.00000003);}}
    #[test]fn export_fixture(){
        let dir=std::env::temp_dir().join(format!("neurothera-ternary-test-{}",std::process::id()));std::fs::create_dir_all(&dir).unwrap();
        let input=dir.join("source.gguf");let output=dir.join("output.gguf");let _=std::fs::remove_file(&output);
        let mut b=b"GGUF".to_vec();b.extend(3u32.to_le_bytes());b.extend(2u64.to_le_bytes());b.extend(2u64.to_le_bytes());
        let putstr=|b:&mut Vec<u8>,s:&str|{b.extend((s.len() as u64).to_le_bytes());b.extend(s.as_bytes());};
        putstr(&mut b,"general.architecture");b.extend(8u32.to_le_bytes());putstr(&mut b,"qwen35");
        putstr(&mut b,"general.file_type");b.extend(4u32.to_le_bytes());b.extend(0u32.to_le_bytes());
        for (name,dims,at) in [("blk.0.ffn_up.weight",vec![64u64,1],0u64),("norm.weight",vec![1u64],256u64)]{
            putstr(&mut b,name);b.extend((dims.len() as u32).to_le_bytes());for d in dims{b.extend(d.to_le_bytes());}b.extend(0u32.to_le_bytes());b.extend(at.to_le_bytes());
        }
        while b.len()%32!=0{b.push(0);}
        for i in 0..64{b.extend((if i%2==0{0.5f32}else{-0.5f32}).to_le_bytes());}b.extend(1.25f32.to_le_bytes());
        std::fs::write(&input,&b).unwrap();convert(&input,&output,"ffn").unwrap();let m=Model::open(&output).unwrap();
        assert_eq!(m.tensors[0].kind,Q2);assert_eq!(m.tensors[0].bytes,18);assert_eq!(m.tensors[1].kind,0);
        let mut f=File::open(&output).unwrap();f.seek(SeekFrom::Start(m.tensors[1].offset)).unwrap();let mut v=[0;4];f.read_exact(&mut v).unwrap();assert_eq!(f32::from_le_bytes(v),1.25);
        assert!(convert(&input,&output,"ffn").is_err());assert_eq!(std::fs::read(&input).unwrap(),b);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
