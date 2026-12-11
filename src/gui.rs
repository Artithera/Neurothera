//! Native dark Win32 research studio. No GUI framework or external crates.
use crate::Result;
use std::{
    ffi::c_void, io::{BufRead,BufReader}, os::windows::process::CommandExt,
    process::{Command,Stdio}, ptr::{null,null_mut}, sync::{mpsc::{self,Receiver},OnceLock},
    thread,
};
type H=*mut c_void;
type L=isize;
type W=usize;
#[repr(C)] struct Msg{hwnd:H,message:u32,wparam:W,lparam:L,time:u32,x:i32,y:i32,private:u32}
#[repr(C)] struct Class{style:u32,proc:Option<unsafe extern "system" fn(H,u32,W,L)->L>,cls_extra:i32,wnd_extra:i32,instance:H,icon:H,cursor:H,background:H,menu:*const u16,name:*const u16}
#[repr(C)] #[derive(Clone,Copy)] struct Rect{left:i32,top:i32,right:i32,bottom:i32}
#[repr(C)] struct Point{x:i32,y:i32}
#[repr(C)] struct MinMax{reserved:Point,max_size:Point,max_pos:Point,min_track:Point,max_track:Point}
#[repr(C)] struct DrawItem{ctl_type:u32,ctl_id:u32,item_id:u32,action:u32,state:u32,item:H,dc:H,rect:Rect,data:usize}
#[repr(C)] struct OpenFile{size:u32,owner:H,instance:H,filter:*const u16,custom:*mut u16,max_custom:u32,filter_index:u32,file:*mut u16,max_file:u32,file_title:*mut u16,max_title:u32,initial:*const u16,title:*const u16,flags:u32,offset:u16,extension:u16,default_ext:*const u16,custom_data:L,hook:H,template:*const u16,reserved:H,reserved_n:u32,flags_ex:u32}
#[link(name="user32")] extern "system"{
    fn RegisterClassW(c:*const Class)->u16;
    fn CreateWindowExW(ex:u32,cls:*const u16,name:*const u16,style:u32,x:i32,y:i32,w:i32,h:i32,parent:H,menu:H,inst:H,param:H)->H;
    fn DefWindowProcW(h:H,m:u32,w:W,l:L)->L;
    fn ShowWindow(h:H,n:i32)->i32;fn UpdateWindow(h:H)->i32;
    fn GetMessageW(m:*mut Msg,h:H,a:u32,b:u32)->i32;fn TranslateMessage(m:*const Msg)->i32;fn DispatchMessageW(m:*const Msg)->L;
    fn IsDialogMessageW(h:H,m:*mut Msg)->i32;
    fn PostQuitMessage(n:i32);fn SetWindowTextW(h:H,s:*const u16)->i32;
    fn GetWindowTextLengthW(h:H)->i32;fn GetWindowTextW(h:H,s:*mut u16,n:i32)->i32;
    fn SendMessageW(h:H,m:u32,w:W,l:L)->L;
    fn SetTimer(h:H,id:W,ms:u32,cb:H)->W;fn KillTimer(h:H,id:W)->i32;
    fn EnableWindow(h:H,b:i32)->i32;fn LoadCursorW(h:H,n:*const u16)->H;
    fn GetWindowLongPtrW(h:H,n:i32)->L;fn SetWindowLongPtrW(h:H,n:i32,v:L)->L;
    fn GetClientRect(h:H,r:*mut Rect)->i32;fn MoveWindow(h:H,x:i32,y:i32,w:i32,hh:i32,repaint:i32)->i32;
    fn GetDlgCtrlID(h:H)->i32;fn FillRect(dc:H,r:*const Rect,brush:H)->i32;
    fn FrameRect(dc:H,r:*const Rect,brush:H)->i32;fn DrawTextW(dc:H,text:*const u16,n:i32,r:*mut Rect,format:u32)->i32;
    fn DrawFocusRect(dc:H,r:*const Rect)->i32;fn InvalidateRect(h:H,r:*const Rect,erase:i32)->i32;
}
#[link(name="kernel32")] extern "system"{fn GetModuleHandleW(s:*const u16)->H;}
#[link(name="gdi32")] extern "system"{
    fn CreateSolidBrush(color:u32)->H;
    fn SetTextColor(dc:H,c:u32)->u32;fn SetBkColor(dc:H,c:u32)->u32;fn SetBkMode(dc:H,mode:i32)->i32;
    fn SelectObject(dc:H,obj:H)->H;
    fn CreateFontW(height:i32,width:i32,esc:i32,orientation:i32,weight:i32,italic:u32,underline:u32,strike:u32,charset:u32,out:u32,clip:u32,quality:u32,pitch:u32,face:*const u16)->H;
}
#[link(name="dwmapi")] extern "system"{fn DwmSetWindowAttribute(h:H,a:u32,v:*const c_void,n:u32)->i32;}
#[link(name="uxtheme")] extern "system"{fn SetWindowTheme(h:H,app:*const u16,ids:*const u16)->i32;}
#[link(name="comdlg32")] extern "system"{fn GetOpenFileNameW(f:*mut OpenFile)->i32;}
const CHILD:u32=0x50000000;
const TAB:u32=0x10000;
const EDIT:u32=CHILD|TAB|0x80;
const USER:i32=-21;
const fn rgb(r:u32,g:u32,b:u32)->u32 {r|(g<<8)|(b<<16)}
const BG:u32=rgb(12,14,17);
const INPUT:u32=rgb(24,28,34);
const CONSOLE:u32=rgb(15,18,22);
const BORDER:u32=rgb(48,56,65);
const FG:u32=rgb(230,234,240);
const MUTED:u32=rgb(153,164,178);
const ACCENT:u32=rgb(49,212,157);
const ACCENT_PRESS:u32=rgb(34,167,123);
const BTN:u32=rgb(31,37,44);
const DISABLED:u32=rgb(45,51,58);
struct Theme{brushes:[usize;8],fonts:[usize;5]}
static THEME:OnceLock<Theme>=OnceLock::new();
fn theme()->&'static Theme{THEME.get().expect("theme initialized")}
fn brush(i:usize)->H{theme().brushes[i] as H}
fn font(i:usize)->H{theme().fonts[i] as H}
fn wide(s:&str)->Vec<u16>{s.encode_utf16().chain(Some(0)).collect()}
unsafe fn init_theme(){
    let brushes=[BG,INPUT,CONSOLE,BORDER,ACCENT,ACCENT_PRESS,BTN,DISABLED].map(|c|CreateSolidBrush(c) as usize);
    let fonts=[(-15,400,"Segoe UI"),(-28,600,"Segoe UI"),(-18,600,"Segoe UI"),(-14,400,"Consolas"),(-13,400,"Segoe UI")]
        .map(|(height,weight,face)|CreateFontW(height,0,0,0,weight,0,0,0,1,0,0,5,0,wide(face).as_ptr()) as usize);
    let _=THEME.set(Theme{brushes,fonts});
}
enum Event{Line(String),Done(bool)}
struct State{
    fields:Vec<H>,labels:Vec<H>,log:H,buttons:[H;6],header:H,subtitle:H,
    config:H,results:H,status:H,footer:H,rx:Option<Receiver<Event>>,text:String,optimizing:bool,saved_fields:Vec<String>,
}
unsafe fn ctl(parent:H,cls:&str,name:&str,style:u32,id:usize,font_id:usize)->H{
    let c=CreateWindowExW(0,wide(cls).as_ptr(),wide(name).as_ptr(),style,0,0,1,1,parent,id as H,GetModuleHandleW(null()),null_mut());
    SendMessageW(c,0x30,font(font_id) as W,1);
    if cls=="EDIT"{
        SendMessageW(c,0xD3,3,(8<<16)|8);
        SendMessageW(c,0xC5,if id==3{200_000}else{32767},0);
        let _=SetWindowTheme(c,wide("DarkMode_Explorer").as_ptr(),null());
    }
    c
}
unsafe fn get(h:H)->String{
    let n=GetWindowTextLengthW(h).max(0);
    let mut s=vec![0;n as usize+1];
    let len=GetWindowTextW(h,s.as_mut_ptr(),n+1).max(0);
    String::from_utf16_lossy(&s[..len as usize])
}
unsafe fn put(h:H,s:&str){SetWindowTextW(h,wide(s).as_ptr());}
unsafe fn move_ctl(h:H,x:i32,y:i32,w:i32,hh:i32){MoveWindow(h,x,y,w.max(1),hh.max(1),1);}
unsafe fn layout(h:H,s:&State){
    let mut r=Rect{left:0,top:0,right:0,bottom:0};GetClientRect(h,&mut r);
    let (w,hh)=(r.right,r.bottom);
    let left=344;let pad=24;let right=left+pad*2;let rw=(w-right-pad).max(1);
    move_ctl(s.header,pad,17,440,38);
    move_ctl(s.subtitle,pad,57,w-pad*2,22);
    move_ctl(s.config,pad,100,176,28);
    move_ctl(s.results,right,100,rw-190,28);
    move_ctl(s.status,right,132,rw,22);
    // Compact form with two columns for numeric experiment parameters.
    let half=(left-12)/2;
    let layouts=if s.optimizing{[(pad,143,left-86),(pad,202,left),(pad,261,left),(pad,320,left),(pad,379,left),(pad,438,half),(pad+half+12,438,half),(pad,497,left)]}else{[(pad,143,left-86),(pad,213,half),(pad+half+12,213,half),(pad,283,half),(pad+half+12,283,half),(pad,353,left),(pad,423,left),(pad,493,left)]};
    for (i,&(x,y,fw)) in layouts.iter().enumerate(){
        move_ctl(s.labels[i],x,y,fw,20);
        move_ctl(s.fields[i],x,y+23,fw,30);
    }
    move_ctl(s.buttons[2],pad+left-78,166,78,30);
    move_ctl(s.buttons[0],pad,562,half,36);
    move_ctl(s.buttons[1],pad+half+12,562,half,36);
    move_ctl(s.buttons[3],w-pad-170,96,82,30);
    move_ctl(s.buttons[4],w-pad-80,96,80,30);
    move_ctl(s.buttons[5],pad+180,96,164,30);
    move_ctl(s.log,right,164,rw,(hh-202).max(80));
    move_ctl(s.footer,pad,hh-28,w-pad*2,22);
    InvalidateRect(h,null(),1);
}
unsafe fn append(s:&mut State,line:&str){
    s.text.push_str(line);s.text.push_str("\r\n");
    if s.text.len()>160_000{
        let mut n=s.text.len()-120_000;
        while !s.text.is_char_boundary(n){n+=1;}s.text.drain(..n);
    }
}
unsafe fn refresh(s:&State){
    put(s.log,&s.text);
    SendMessageW(s.log,0xB1,usize::MAX,-1);
    SendMessageW(s.log,0xB7,0,0);
}
unsafe fn browse(h:H,field:H){
    let mut file=vec![0u16;32768];
    let existing=get(field);
    let v:Vec<u16>=existing.encode_utf16().take(file.len()-1).collect();
    file[..v.len()].copy_from_slice(&v);
    let filter=wide("GGUF model (*.gguf)\0*.gguf\0All files (*.*)\0*.*\0");
    let title=wide("Select a pretrained model");
    let mut f:OpenFile=std::mem::zeroed();
    f.size=std::mem::size_of::<OpenFile>() as u32;f.owner=h;f.filter=filter.as_ptr();
    f.filter_index=1;f.file=file.as_mut_ptr();f.max_file=file.len() as u32;f.title=title.as_ptr();
    f.flags=0x00080000|0x00001000|0x00000800|0x00000008;
    if GetOpenFileNameW(&mut f)!=0{SetWindowTextW(field,file.as_ptr());}
}
unsafe fn switch_mode(s:&mut State){
    if s.rx.is_some(){return;}
    let current:Vec<_>=s.fields.iter().map(|&h|get(h)).collect();
    let model=current[0].clone();
    let prior=std::mem::replace(&mut s.saved_fields,current);
    s.optimizing=!s.optimizing;
    let labels=if s.optimizing{
        ["GGUF model","llama.cpp binary directory","Calibration text path","Validation text path","New output directory","Max PPL ratio","GPU layers","Validation chunks"]
    }else{
        ["GGUF model","Layer index","Group size","Retention fraction","Max relative error","Evaluation activations (optional)","Calibration activations (optional)","Workspace budget (MiB)"]
    };
    for i in 0..8{put(s.labels[i],labels[i]);put(s.fields[i],if i==0{&model}else{&prior[i]});}
    put(s.config,if s.optimizing{"Model optimization"}else{"Research configuration"});
    put(s.buttons[1],if s.optimizing{"Optimize model"}else{"Compare routing"});
    put(s.buttons[5],if s.optimizing{"Research"}else{"Optimizer"});
    put(s.status,if s.optimizing{"Ready | Calibration and CPU/GPU quality gates"}else{"Ready | Isolated layer research"});
}
unsafe fn launch(s:&mut State,inspect:bool){
    if s.rx.is_some(){return;}
    let v:Vec<_>=s.fields.iter().map(|&h|get(h)).collect();
    if v[0].trim().is_empty(){append(s,"Select a GGUF model first.");refresh(s);return;}
    let args=if !inspect && s.optimizing{vec!["optimize".into(),v[0].clone(),v[1].clone(),v[2].clone(),v[3].clone(),v[4].clone(),v[5].clone(),v[6].clone(),v[7].clone()]}else if inspect{vec!["inspect".to_string(),v[0].clone()]}else{
        vec!["compare".into(),v[0].clone(),v[1].clone(),v[2].clone(),v[3].clone(),v[4].clone(),
        if v[5].is_empty(){"-".into()}else{v[5].clone()},if v[6].is_empty(){"-".into()}else{v[6].clone()},v[7].clone()]
    };
    let (tx,rx)=mpsc::channel();s.rx=Some(rx);s.text.clear();
    append(s,if inspect{"Inspecting model..."}else if s.optimizing{"Running calibrated progressive optimization..."}else{"Running comparative routing experiment..."});refresh(s);
    put(s.status,"Running  |  Processing model data");
    for &b in &s.buttons[..3]{EnableWindow(b,0);}EnableWindow(s.buttons[5],0);
    for &f in &s.fields{EnableWindow(f,0);}
    thread::spawn(move||{
        let result=(||->std::io::Result<bool>{
            let mut child=Command::new(std::env::current_exe()?).args(&args).creation_flags(0x08000000)
                .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
            let err=child.stderr.take().unwrap();let t=tx.clone();
            let worker=thread::spawn(move||{for l in BufReader::new(err).lines().map_while(std::result::Result::ok){let _=t.send(Event::Line(l));}});
            for l in BufReader::new(child.stdout.take().unwrap()).lines().map_while(std::result::Result::ok){let _=tx.send(Event::Line(l));}
            let status=child.wait()?;let _=worker.join();let _=tx.send(Event::Line(format!("\nProcess finished: {status}")));Ok(status.success())
        })();
        match result{Ok(ok)=>{let _=tx.send(Event::Done(ok));},Err(e)=>{let _=tx.send(Event::Line(format!("Error: {e}")));let _=tx.send(Event::Done(false));}}
    });
}
unsafe fn draw_button(d:&DrawItem)->L{
    let disabled=d.state&4!=0;let pressed=d.state&1!=0;let primary=d.ctl_id==2;
    let b=if disabled{7}else if primary{if pressed{5}else{4}}else if pressed{1}else{6};
    FillRect(d.dc,&d.rect,brush(b));
    if !primary||disabled{FrameRect(d.dc,&d.rect,brush(3));}
    SetBkMode(d.dc,1);
    SetTextColor(d.dc,if disabled{MUTED}else if primary{BG}else{FG});
    let old=SelectObject(d.dc,font(0));let text=wide(&get(d.item));let mut r=d.rect;
    DrawTextW(d.dc,text.as_ptr(),-1,&mut r,0x25|0x800);
    SelectObject(d.dc,old);
    if d.state&0x10!=0{let r=Rect{left:d.rect.left+4,top:d.rect.top+4,right:d.rect.right-4,bottom:d.rect.bottom-4};DrawFocusRect(d.dc,&r);}
    1
}
unsafe fn color_control(dc:H,ctrl:H)->L{
    let id=GetDlgCtrlID(ctrl);
    let (bg,fg,b)=if id==3{(CONSOLE,FG,2)}else if (100..108).contains(&id){(INPUT,FG,1)}
        else if id==12{(BG,ACCENT,0)}else if id==11||id==15||(200..208).contains(&id){(BG,MUTED,0)}
        else{(BG,FG,0)};
    SetTextColor(dc,fg);SetBkColor(dc,bg);brush(b) as L
}
unsafe extern "system" fn window(h:H,m:u32,w:W,l:L)->L{
    match m{
        0x132..=0x138=>return color_control(w as H,l as H),
        0x2B=>{if l!=0{return draw_button(&*(l as *const DrawItem));}},
        0x24=>{if l!=0{let mm=&mut *(l as *mut MinMax);mm.min_track=Point{x:1040,y:710};}return 0;},
        _=>{}
    }
    if m==1{
        let mut fields=Vec::new();let mut labels=Vec::new();
        let header=ctl(h,"STATIC","Neurothera Studio",CHILD,10,1);
        let subtitle=ctl(h,"STATIC","PRETRAINED MODEL RESEARCH  /  ADAPTIVE EXECUTION",CHILD,11,4);
        let config=ctl(h,"STATIC","Experiment configuration",CHILD,13,2);
        let results=ctl(h,"STATIC","Experiment results",CHILD,14,2);
        let status=ctl(h,"STATIC","Ready  |  Select a model to begin",CHILD,12,4);
        let footer=ctl(h,"STATIC","NEUROTHERA  /  v0.3   |   CPU research runtime   |   Original model weights remain unchanged",CHILD,15,4);
        for (i,(label,value)) in [("GGUF model",""),("Layer index","0"),("Group size","256"),("Retention fraction","0.50"),("Max relative error","0.05"),("Evaluation activations (optional)",""),("Calibration activations (optional)",""),("Workspace budget (MiB)","64")].iter().enumerate(){
            labels.push(ctl(h,"STATIC",label,CHILD,200+i,0));
            fields.push(ctl(h,"EDIT",value,EDIT,100+i,0));
        }
        let buttons=[
            ctl(h,"BUTTON","Inspect model",CHILD|TAB|0xB,1,0),
            ctl(h,"BUTTON","Compare routing",CHILD|TAB|0xB,2,0),
            ctl(h,"BUTTON","Browse",CHILD|TAB|0xB,4,0),
            ctl(h,"BUTTON","Copy",CHILD|TAB|0xB,5,0),
            ctl(h,"BUTTON","Clear",CHILD|TAB|0xB,6,0),
            ctl(h,"BUTTON","Optimizer",CHILD|TAB|0xB,7,0),
        ];
        let log=ctl(h,"EDIT","",CHILD|TAB|0x00200000|0x0004|0x0040|0x0800,3,3);
        let mut s=Box::new(State{fields,labels,log,buttons,header,subtitle,config,results,status,footer,rx:None,text:String::new(),optimizing:false,saved_fields:vec![String::new(),String::new(),String::new(),String::new(),"results-ternary".into(),"1.10".into(),"99".into(),"4".into()]});
        append(&mut s,"Neurothera Studio");
        append(&mut s,"Select a GGUF model to inspect its tensor inventory or compare adaptive routing.");
        append(&mut s,"Results distinguish logical weight reads, execution time, numerical error and process memory.");
        refresh(&s);
        let p=Box::into_raw(s);SetWindowLongPtrW(h,USER,p as L);layout(h,&*p);
        SetTimer(h,1,100,null_mut());return 0;
    }
    let p=GetWindowLongPtrW(h,USER) as *mut State;
    if !p.is_null(){
        match m{
            5=>{layout(h,&*p);return 0;}
            0x111=>{
                // Only button clicks. Edit notifications can be synchronous during layout and updates.
                let id=w&0xffff;
                if (w>>16)&0xffff!=0||!matches!(id,1|2|4|5|6|7){return 0;}
                if id==4{let field=(&(*p).fields)[0];browse(h,field);return 0;}
                let s=&mut *p;
                match id{
                    1=>launch(s,true),2=>launch(s,false),
                    5=>{SendMessageW(s.log,0xB1,0,-1);SendMessageW(s.log,0x301,0,0);SendMessageW(s.log,0xB1,usize::MAX,-1);},
                    6=>{s.text.clear();refresh(s);},
                    7=>{switch_mode(s);layout(h,s);},
                    _=>{}
                }return 0;
            }
            0x113=>{
                let s=&mut *p;let mut events=Vec::new();let mut disconnected=false;
                if let Some(rx)=&s.rx{
                    for _ in 0..200{match rx.try_recv(){Ok(v)=>events.push(v),Err(mpsc::TryRecvError::Disconnected)=>{disconnected=true;break;},Err(_)=>break}}
                }
                let changed=!events.is_empty();let mut done=None;
                for e in events{match e{Event::Line(line)=>append(s,&line),Event::Done(ok)=>done=Some(ok)}}
                if changed{refresh(s);}
                if let Some(ok)=done.or(if disconnected{Some(false)}else{None}){
                    s.rx=None;
                    put(s.status,if ok{"Complete  |  Results available"}else{"Failed  |  See console for details"});
                    for &b in &s.buttons[..3]{EnableWindow(b,1);}EnableWindow(s.buttons[5],1);
                    for &f in &s.fields{EnableWindow(f,1);}
                }return 0;
            }
            2=>{KillTimer(h,1);SetWindowLongPtrW(h,USER,0);drop(Box::from_raw(p));PostQuitMessage(0);return 0;}
            _=>{}
        }
    }
    DefWindowProcW(h,m,w,l)
}
pub fn run()->Result<()> {unsafe{
    init_theme();
    let instance=GetModuleHandleW(null());let name=wide("NeurotheraStudio");
    let c=Class{style:3,proc:Some(window),cls_extra:0,wnd_extra:0,instance,icon:null_mut(),cursor:LoadCursorW(null_mut(),32512usize as *const u16),background:brush(0),menu:null(),name:name.as_ptr()};
    if RegisterClassW(&c)==0{return Err(std::io::Error::last_os_error().into());}
    let h=CreateWindowExW(0,name.as_ptr(),wide("Neurothera Studio").as_ptr(),0x00CF0000,80,80,1160,780,null_mut(),null_mut(),instance,null_mut());
    if h.is_null(){return Err(std::io::Error::last_os_error().into());}
    let dark:i32=1;
    if DwmSetWindowAttribute(h,20,(&dark as *const i32).cast(),4)<0{
        let _=DwmSetWindowAttribute(h,19,(&dark as *const i32).cast(),4);
    }
    ShowWindow(h,5);UpdateWindow(h);
    let mut msg:Msg=std::mem::zeroed();
    loop{
        let n=GetMessageW(&mut msg,null_mut(),0,0);
        if n<0{return Err(std::io::Error::last_os_error().into());}if n==0{break;}
        if IsDialogMessageW(h,&mut msg)==0{TranslateMessage(&msg);DispatchMessageW(&msg);}
    }
    // Brushes/fonts live for the GUI process; Windows reclaims them at exit.
    Ok(())
}}
