#[cfg(windows)]
pub fn process_memory()->Option<(usize,usize)> {
    use std::ffi::c_void;
    #[repr(C)]struct Counters { cb:u32,faults:u32,peak_working:usize,working:usize,peak_paged:usize,paged:usize,peak_nonpaged:usize,nonpaged:usize,pagefile:usize,peak_pagefile:usize }
    #[link(name="kernel32")]extern "system"{fn GetCurrentProcess()->*mut c_void;}
    #[link(name="psapi")]extern "system"{fn GetProcessMemoryInfo(h:*mut c_void,p:*mut Counters,cb:u32)->i32;}
    unsafe{let mut c:Counters=std::mem::zeroed();c.cb=std::mem::size_of::<Counters>() as u32;
        let cb=c.cb;
        if GetProcessMemoryInfo(GetCurrentProcess(),&mut c,cb)==0{None}else{Some((c.working,c.peak_working))}}
}
#[cfg(target_os="linux")]
pub fn process_memory()->Option<(usize,usize)>{
    let s=std::fs::read_to_string("/proc/self/status").ok()?;
    let get=|name:&str|s.lines().find(|x|x.starts_with(name))?.split_whitespace().nth(1)?.parse::<usize>().ok()?.checked_mul(1024);
    Some((get("VmRSS:")?,get("VmHWM:")?))
}
#[cfg(not(any(windows,target_os="linux")))]
pub fn process_memory()->Option<(usize,usize)>{None}
