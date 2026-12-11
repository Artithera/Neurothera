//! Offline calibration and progressive quality gated Q2_0 exports.
use crate::{calibration::Importance,gguf::Model,ternary,Result};
use std::{collections::BTreeMap,fs::{self,OpenOptions},io::Write,path::{Path,PathBuf},process::{Command,Stdio},time::Instant};

struct Tools{imatrix:PathBuf,ppl:PathBuf,completion:PathBuf}
fn tool(dir:&Path,name:&str)->Result<PathBuf>{
    let p=dir.join(format!("{name}{}",std::env::consts::EXE_SUFFIX));
    if !p.is_file(){return Err(format!("missing llama.cpp executable: {}",p.display()).into());}
    Ok(p.canonicalize()?)
}
impl Tools{
    fn new(dir:&Path)->Result<Self>{
        let completion=tool(dir,"llama-completion").or_else(|_|tool(dir,"llama-cli"))?;
        Ok(Self{imatrix:tool(dir,"llama-imatrix")?,ppl:tool(dir,"llama-perplexity")?,completion})
    }
}
fn file(path:&str)->Result<PathBuf>{let p=Path::new(path).canonicalize()?;if !p.is_file(){return Err("expected regular input file".into());}Ok(p)}
fn corpus(path:&str)->Result<PathBuf>{
    let p=file(path)?;let n=fs::metadata(&p)?.len();
    if !(4096..=64*1024*1024).contains(&n){return Err("corpus must contain 4 KiB to 64 MiB of plain text".into());}Ok(p)
}
fn output(cmd:&mut Command,log:&Path)->Result<String>{
    println!("Running {:?}",cmd);
    let start=Instant::now();
    let out=cmd.stdin(Stdio::null()).output()?;
    let mut f=OpenOptions::new().create_new(true).write(true).open(log)?;
    writeln!(f,"Command: {cmd:?}\nElapsed: {:.3}s\nExit: {}\n--- stdout ---",start.elapsed().as_secs_f64(),out.status)?;
    f.write_all(&out.stdout)?;f.write_all(b"\n--- stderr ---\n")?;f.write_all(&out.stderr)?;
    let text=format!("{}\n{}",String::from_utf8_lossy(&out.stdout),String::from_utf8_lossy(&out.stderr));
    if !out.status.success(){return Err(format!("llama.cpp exited {}; see {}",out.status,log.display()).into());}
    println!("Completed in {:.1}s; log {}",start.elapsed().as_secs_f64(),log.display());
    Ok(text)
}
fn common(cmd:&mut Command,model:&Path,ngl:u32){
    cmd.arg("-m").arg(model).args(["-c","512","-b","512","-ub","128","-t","4","-ngl",&ngl.to_string()]);
}
fn parse_ppl(s:&str)->Result<f64>{
    let x=s.lines().rev().find_map(|l|l.split_once("Final estimate: PPL =").map(|(_,v)|v))
        .and_then(|v|v.split_whitespace().next()).and_then(|v|v.parse::<f64>().ok())
        .filter(|v|v.is_finite()&&*v>=1.);
    x.ok_or_else(||"No finite final perplexity result; inspect the llama.cpp log".into())
}
fn perplexity(t:&Tools,model:&Path,eval:&Path,ngl:u32,chunks:u32,log:&Path)->Result<f64>{
    let mut cmd=Command::new(&t.ppl);common(&mut cmd,model,ngl);
    cmd.arg("-f").arg(eval).args(["--chunks",&chunks.to_string()]);
    let v=parse_ppl(&output(&mut cmd,log)?)?;
    println!("PPL (GPU layers {ngl}): {v:.6}");Ok(v)
}
const PROMPTS:[&str;3]=[
    "Explain how a computer processor works.",
    "Solve 3x² + 7x − 6 = 0. Show your reasoning.",
    "Write a Rust binary search function for a sorted slice."
];
fn sample(t:&Tools,model:&Path,ngl:u32,dir:&Path,prefix:&str)->Result<()>{
    for (i,p) in PROMPTS.iter().enumerate(){
        let mut cmd=Command::new(&t.completion);common(&mut cmd,model,ngl);
        // Match deterministic raw completion prompts across models; manual chat-template
        // validation in LM Studio remains separate. No MTP or external draft is requested.
        cmd.args(["-no-cnv","--no-display-prompt","-n","128","--temp","0","--seed","42","-p",&format!("Question: {p}\nAnswer:")]);
        output(&mut cmd,&dir.join(format!("{prefix}-sample-{i}.log")))?;
    }
    Ok(())
}
fn append_report(dir:&Path,s:&str)->Result<()>{
    let mut f=OpenOptions::new().create(true).append(true).open(dir.join("report.txt"))?;writeln!(f,"{s}")?;f.flush()?;println!("{s}");Ok(())
}
fn new_dir(s:&str)->Result<PathBuf>{let p=Path::new(s);fs::create_dir(p)?;Ok(p.canonicalize()?)}
fn args_settings(args:&[String],start:usize)->Result<(f64,u32,u32)>{
    let max:f64=args.get(start).map(|x|x.parse()).transpose()?.unwrap_or(1.10);
    let gpu:u32=args.get(start+1).map(|x|x.parse()).transpose()?.unwrap_or(99);
    let chunks:u32=args.get(start+2).map(|x|x.parse()).transpose()?.unwrap_or(4);
    if !max.is_finite()||!(1.0..=2.0).contains(&max)||gpu>999||!(1..=128).contains(&chunks){
        return Err("max PPL ratio must be 1..=2, GPU layers 0..=999, validation chunks 1..=128".into());
    }Ok((max,gpu,chunks))
}
fn evaluate(t:&Tools,model:&Path,eval:&Path,ngl:u32,chunks:u32,dir:&Path,prefix:&str)->Result<(f64,f64)>{
    let cpu=perplexity(t,model,eval,0,chunks,&dir.join(format!("{prefix}-cpu-ppl.log")))?;
    let gpu=if ngl==0{cpu}else{perplexity(t,model,eval,ngl,chunks,&dir.join(format!("{prefix}-gpu-ppl.log")))?};
    Ok((cpu,gpu))
}
fn passes(base:(f64,f64),candidate:(f64,f64),max:f64)->bool{candidate.0/base.0<=max&&candidate.1/base.1<=max}
pub fn run(args:&[String])->Result<()>{
    let input=file(&args[0])?;let t=Tools::new(Path::new(&args[1]))?;
    let cal=corpus(&args[2])?;let eval=corpus(&args[3])?;
    if cal==eval || (fs::metadata(&cal)?.len()==fs::metadata(&eval)?.len()&&fs::read(&cal)?==fs::read(&eval)?){
        return Err("calibration and validation corpora must be different".into());
    }
    let (max,gpu,chunks)=args_settings(args,5)?;
    let m=Model::open(&input)?;
    if m.architecture!="qwen35"||m.split{return Err("requires single file qwen35 model".into());}
    if m.tensors.iter().any(|x|x.kind==42){return Err("use original intact model, not an earlier ternary export".into());}
    let dir=new_dir(&args[4])?;
    append_report(&dir,&format!("Original: {}\nCalibration: {}\nValidation: {}\nMaximum PPL ratio: {max}; GPU layers: {gpu}; validation chunks: {chunks}",input.display(),cal.display(),eval.display()))?;
    let baseline=evaluate(&t,&input,&eval,gpu,chunks,&dir,"original")?;
    append_report(&dir,&format!("Original CPU PPL {:.6}; GPU PPL {:.6}",baseline.0,baseline.1))?;
    sample(&t,&input,gpu,&dir,"original")?;
    // Produce actual activation-energy calibration with the unmodified original model.
    let imfile=dir.join("importance.dat");
    let mut cmd=Command::new(&t.imatrix);common(&mut cmd,&input,gpu);
    cmd.arg("-f").arg(&cal).arg("-o").arg(&imfile).args(["--output-format","dat","--chunks","16","--no-ppl"]);
    output(&mut cmd,&dir.join("calibration.log"))?;
    let im=Importance::load(&imfile)?;
    let mut layer_scores:BTreeMap<u32,Vec<f64>>=BTreeMap::new();
    for tensor in &m.tensors{
        if ternary::selected(tensor,"ffn"){
            let layer=ternary::layer_id(&tensor.name).ok_or("invalid FFN name")?;
            let score=ternary::sensitivity(&input,tensor,im.require(tensor)?)?;
            layer_scores.entry(layer).or_default().push(score);
        }
    }
    if layer_scores.is_empty(){return Err("no calibrated FFN layers".into());}
    let mut layers:Vec<_>=layer_scores.into_iter().map(|(id,s)|(id,s.iter().sum::<f64>()/s.len() as f64)).collect();
    layers.sort_by(|a,b|a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    append_report(&dir,&format!("Layer order (sampled weighted local error; heuristic): {layers:?}"))?;
    let order:Vec<u32>=layers.iter().map(|x|x.0).collect();
    let mut stages=vec![1,4,8,16,order.len()];stages.retain(|&x|x<=order.len());stages.sort_unstable();stages.dedup();
    let mut last:Option<PathBuf>=None;
    for n in stages{
        let model=dir.join(format!("stage-{n}.gguf"));let prefix=format!("stage-{n}");
        append_report(&dir,&format!("Stage {n}: converting layers {:?}",&order[..n]))?;
        ternary::convert_plan(&input,&model,"ffn",Some(&order[..n]),Some(&im))?;
        let result=evaluate(&t,&model,&eval,gpu,chunks,&dir,&prefix);
        match result{
            Ok(p) if passes(baseline,p,max)=>{
                append_report(&dir,&format!("PROVISIONAL PASS {n}: CPU ratio {:.6}, GPU ratio {:.6}",p.0/baseline.0,p.1/baseline.1))?;
                // Preserve samples before replacing a prior passing candidate.
                if let Err(e)=sample(&t,&model,gpu,&dir,&prefix){
                    append_report(&dir,&format!("REJECT {n}: generation command failed: {e}"))?;fs::remove_file(&model)?;break;
                }
                if let Some(old)=last.replace(model){fs::remove_file(old)?;}
            }
            Ok(p)=>{
                append_report(&dir,&format!("REJECT {n}: CPU ratio {:.6}, GPU ratio {:.6}; exceeds {max}",p.0/baseline.0,p.1/baseline.1))?;
                fs::remove_file(&model)?;break;
            }
            Err(e)=>{
                append_report(&dir,&format!("REJECT {n}: validation execution failed: {e}"))?;
                fs::remove_file(&model)?;break;
            }
        }
    }
    if let Some(p)=last{
        let best=dir.join("best.gguf");fs::rename(&p,&best)?;
        append_report(&dir,&format!("Best provisional candidate: {}. Inspect sample logs and evaluate on a separate final test set before deployment.",best.display()))?;
    }else{append_report(&dir,"No stage passed. Original preserved. Do not deploy a converted model.")?;}
    append_report(&dir,"PPL screening is not a guarantee of reasoning or behavioral retention. No measured energy or GPU speed claim.")?;
    Ok(())
}
pub fn validate(args:&[String])->Result<()>{
    let original=file(&args[0])?;let candidate=file(&args[1])?;
    let t=Tools::new(Path::new(&args[2]))?;let eval=corpus(&args[3])?;
    let (max,gpu,chunks)=args_settings(args,5)?;
    let dir=new_dir(&args[4])?;
    let baseline=evaluate(&t,&original,&eval,gpu,chunks,&dir,"original")?;
    let proposed=evaluate(&t,&candidate,&eval,gpu,chunks,&dir,"candidate")?;
    append_report(&dir,&format!("Original {baseline:?}; candidate {proposed:?}; CPU ratio {:.6}; GPU ratio {:.6}; PPL gate {}",proposed.0/baseline.0,proposed.1/baseline.1,if passes(baseline,proposed,max){"PASS"}else{"FAIL"}))?;
    // Compare matching deterministic prompts on CPU and configured GPU; retain logs even for failures.
    sample(&t,&original,0,&dir,"original-cpu")?;sample(&t,&candidate,0,&dir,"candidate-cpu")?;
    if gpu!=0{sample(&t,&original,gpu,&dir,"original-gpu")?;sample(&t,&candidate,gpu,&dir,"candidate-gpu")?;}
    Ok(())
}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn parses_ppl(){assert_eq!(parse_ppl("log\nFinal estimate: PPL = 5.1234 +/- 0.4").unwrap(),5.1234);assert!(parse_ppl("Final estimate: PPL = nan").is_err());assert!(parse_ppl("chunk 1").is_err());}
    #[test]fn checks_both_backends(){assert!(passes((5.,5.),(5.1,5.2),1.1));assert!(!passes((5.,5.),(5.1,6.),1.1));}
}
