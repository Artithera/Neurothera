//! Native Win32 GUI. The CLI runs in a child process; a worker drains its output.
use crate::Result;
use std::{ffi::c_void,io::{BufRead,BufReader},os::windows::process::CommandExt,process::{Command,Stdio},ptr::{null,null_mut},sync::mpsc::{self,Receiver},thread};
type H=*mut c_void;
type L=isize;
type W=usize;
#[repr(C)]struct Msg{hwnd:H,message:u32,wparam:W,lparam:L,time:u32,x:i32,y:i32,private:u32}
#[repr(C)]struct Class{style:u32,proc:Option<unsafe extern "system" fn(H,u32,W,L)->L>,cls_extra:i32,wnd_extra:i32,instance:H,icon:H,cursor:H,background:H,menu:*const u16,name:*const u16}
#[link(name="user32")]extern "system"{
    fn RegisterClassW(c:*const Class)->u16;
    fn CreateWindowExW(ex:u32,cls:*const u16,name:*const u16,style:u32,x:i32,y:i32,w:i32,h:i32,parent:H,menu:H,inst:H,param:H)->H;
    fn DefWindowProcW(h:H,m:u32,w:W,l:L)->L;
    fn ShowWindow(h:H,n:i32)->i32;fn UpdateWindow(h:H)->i32;
    fn GetMessageW(m:*mut Msg,h:H,a:u32,b:u32)->i32;fn TranslateMessage(m:*const Msg)->i32;fn DispatchMessageW(m:*const Msg)->L;
    fn PostQuitMessage(n:i32);fn SetWindowTextW(h:H,s:*const u16)->i32;
    fn GetWindowTextLengthW(h:H)->i32;fn GetWindowTextW(h:H,s:*mut u16,n:i32)->i32;
    fn SendMessageW(h:H,m:u32,w:W,l:L)->L;
    fn SetTimer(h:H,id:W,ms:u32,cb:H)->W;fn KillTimer(h:H,id:W)->i32;
    fn EnableWindow(h:H,b:i32)->i32;fn LoadCursorW(h:H,n:*const u16)->H;
    fn GetWindowLongPtrW(h:H,n:i32)->L;fn SetWindowLongPtrW(h:H,n:i32,v:L)->L;
}
#[link(name="kernel32")]extern "system"{fn GetModuleHandleW(s:*const u16)->H;}
#[link(name="gdi32")]extern "system"{fn GetStockObject(n:i32)->H;}
const CHILD:u32=0x50000000;const EDIT:u32=CHILD|0x00800000|0x80;const USER:i32=-21;
struct State{fields:Vec<H>,log:H,buttons:[H;2],rx:Option<Receiver<String>>,text:String}
fn wide(s:&str)->Vec<u16>{s.encode_utf16().chain(Some(0)).collect()}
unsafe fn ctl(parent:H,cls:&str,name:&str,style:u32,x:i32,y:i32,w:i32,h:i32,id:usize)->H{
    let c=CreateWindowExW(0,wide(cls).as_ptr(),wide(name).as_ptr(),style,x,y,w,h,parent,id as H,GetModuleHandleW(null()),null_mut());
    SendMessageW(c,0x30,GetStockObject(17) as W,1);c
}
unsafe fn get(h:H)->String{let n=GetWindowTextLengthW(h).max(0);let mut s=vec![0;n as usize+1];let len=GetWindowTextW(h,s.as_mut_ptr(),n+1).max(0);String::from_utf16_lossy(&s[..len as usize])}
unsafe fn append(s:&mut State,line:&str){
    s.text.push_str(line);s.text.push_str("\r\n");
    if s.text.len()>160_000 {let mut n=s.text.len()-120_000;while !s.text.is_char_boundary(n){n+=1;}s.text.drain(..n);}
    SetWindowTextW(s.log,wide(&s.text).as_ptr());
    SendMessageW(s.log,0x00B1,usize::MAX,-1);SendMessageW(s.log,0x00B7,0,0);
}
unsafe fn launch(s:&mut State,inspect:bool){
    if s.rx.is_some(){return;}
    let v:Vec<_>=s.fields.iter().map(|&h|get(h)).collect();
    if v[0].trim().is_empty(){append(s,"Enter the path to a GGUF model.");return;}
    let args=if inspect{vec!["inspect".to_string(),v[0].clone()]}else{
        vec!["compare".into(),v[0].clone(),v[1].clone(),v[2].clone(),v[3].clone(),v[4].clone(),
        if v[5].is_empty(){"-".into()}else{v[5].clone()},if v[6].is_empty(){"-".into()}else{v[6].clone()},v[7].clone()]
    };
    let (tx,rx)=mpsc::channel();s.rx=Some(rx);s.text.clear();append(s,"Running experiment...");
    for &b in &s.buttons{EnableWindow(b,0);}
    thread::spawn(move||{
        let result=(||->std::io::Result<()>{
            let mut child=Command::new(std::env::current_exe()?).args(&args).creation_flags(0x08000000)
                .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
            let err=child.stderr.take().unwrap();let t=tx.clone();
            let worker=thread::spawn(move||{for l in BufReader::new(err).lines().map_while(std::result::Result::ok){let _=t.send(l);}});
            for l in BufReader::new(child.stdout.take().unwrap()).lines().map_while(std::result::Result::ok){let _=tx.send(l);}
            let status=child.wait()?;let _=worker.join();let _=tx.send(format!("Process finished: {status}"));Ok(())
        })();if let Err(e)=result{let _=tx.send(format!("Error: {e}"));}
    });
}
unsafe extern "system" fn window(h:H,m:u32,w:W,l:L)->L{
    if m==1{
        let mut fields=Vec::new();
        for (i,(label,value)) in [("GGUF model path",""),("Layer","0"),("Group size","256"),("Retention","0.50"),("Max relative error","0.05"),("Evaluation f32 (optional)",""),("Calibration f32 (optional)",""),("Workspace budget MiB","64")].iter().enumerate(){
            let y=15+i as i32*32;
            ctl(h,"STATIC",label,CHILD,16,y+4,190,24,0);
            fields.push(ctl(h,"EDIT",value,EDIT,210,y,650,25,100+i));
        }
        let inspect=ctl(h,"BUTTON","Inspect model",CHILD|0x10000,16,280,150,34,1);
        let compare=ctl(h,"BUTTON","Compare routing",CHILD|0x10000,176,280,170,34,2);
        let log=ctl(h,"EDIT","",CHILD|0x00800000|0x00200000|0x0004|0x0040|0x0800,16,326,844,330,3);
        let s=Box::new(State{fields,log,buttons:[inspect,compare],rx:None,text:String::new()});
        SetWindowLongPtrW(h,USER,Box::into_raw(s) as L);SetTimer(h,1,100,null_mut());return 0;
    }
    let p=GetWindowLongPtrW(h,USER) as *mut State;
    if !p.is_null(){
        let s=&mut *p;
        match m{
            0x111=>{match w&0xffff{1=>launch(s,true),2=>launch(s,false),_=>{}}return 0;}
            0x113=>{
                let mut lines=Vec::new();let mut done=false;
                if let Some(rx)=&s.rx{for _ in 0..100{match rx.try_recv(){Ok(v)=>lines.push(v),Err(mpsc::TryRecvError::Disconnected)=>{done=true;break;},Err(_)=>break}}}
                for line in lines{append(s,&line);}
                if done{s.rx=None;for &b in &s.buttons{EnableWindow(b,1);}}return 0;
            }
            2=>{KillTimer(h,1);SetWindowLongPtrW(h,USER,0);drop(Box::from_raw(p));PostQuitMessage(0);return 0;}
            _=>{}
        }
    }
    DefWindowProcW(h,m,w,l)
}
pub fn run()->Result<()> {unsafe{
    let instance=GetModuleHandleW(null());let name=wide("NeurotheraStudio");
    let c=Class{style:0,proc:Some(window),cls_extra:0,wnd_extra:0,instance,icon:null_mut(),cursor:LoadCursorW(null_mut(),32512usize as *const u16),background:6usize as H,menu:null(),name:name.as_ptr()};
    if RegisterClassW(&c)==0{return Err(std::io::Error::last_os_error().into());}
    let h=CreateWindowExW(0,name.as_ptr(),wide("Neurothera Studio | Neural Research").as_ptr(),0x00CA0000,100,100,900,720,null_mut(),null_mut(),instance,null_mut());
    if h.is_null(){return Err(std::io::Error::last_os_error().into());}
    ShowWindow(h,5);UpdateWindow(h);
    let mut msg:Msg=std::mem::zeroed();
    loop{let n=GetMessageW(&mut msg,null_mut(),0,0);if n<0{return Err(std::io::Error::last_os_error().into());}if n==0{break;}TranslateMessage(&msg);DispatchMessageW(&msg);}
    Ok(())
}}
