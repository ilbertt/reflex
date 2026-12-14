/* Included in the platform translation unit. Capture Multiboot's framebuffer
 * descriptor *before* map() retires boot-time identity mappings. Only accept
 * 800x600 packed BGRX. Fall back only to a known QEMU standard VGA PCI BAR. */
#define FB_BYTES (800*600*4)
#define FB_VIRTUAL 0x140000000ULL
static u64 fb_base;
static int fb_mode, ps2_keys, ps2_mouse;
static u64 fb_pd[512] ALIGNED,fb_pt[1024] ALIGNED;

static int valid_mmio(u64 base){
    /* 4 KiB aligned, outside the kernel and boot data, 36-bit physical. */
    return !(base&4095) && base>=0x80000000ULL && base+FB_BYTES<=(1ULL<<36);
}

static void capture_video(const u32 *mb){
    if(!(mb[0]&(1u<<12)))return;
    const u8 *p=(const u8 *)mb;
    u64 address;
    memcpy(&address,p+88,8);
    /* Both the packed and ABI-padded Multiboot colour structures occur. */
    const u8 bgr[]={16,8,8,8,0,8};
    if(valid_mmio(address) && mb[24]==3200 && mb[25]==800 && mb[26]==600 &&
       p[108]==32 && p[109]==1 && (!memcmp(p+110,bgr,6)||!memcmp(p+112,bgr,6))){
        fb_base=address;
        fb_mode=1;
    }
}

static u32 pci(unsigned dev,unsigned reg){
    u32 addr=0x80000000|(dev<<11)|reg,result;
    __asm__ volatile("outl %0,%1"::"a"(addr),"d"((u16)0xcf8));
    __asm__ volatile("inl %1,%0":"=a"(result):"d"((u16)0xcfc));
    return result;
}
static void word_out(u16 port,u16 value){
    __asm__ volatile("outw %0,%1"::"a"(value),"d"(port));
}
static u16 vbe_read(u16 index){
    word_out(0x1ce,index);
    u16 result;
    __asm__ volatile("inw %1,%0":"=a"(result):"d"((u16)0x1cf));
    return result;
}
static void vbe(u16 index,u16 value){
    word_out(0x1ce,index);word_out(0x1cf,value);
}
static void qemu_display(void){
    for(int dev=0;dev<32;dev++){
        if(pci(dev,0)!=0x11111234 || !(pci(dev,4)&2))continue;
        u32 bar=pci(dev,0x10);
        if((bar&7)||!valid_mmio(bar&~15u))continue;
        u16 id=vbe_read(0);
        if(id<0xb0c2||id>0xb0c5)continue;
        vbe(4,0);vbe(1,800);vbe(2,600);vbe(3,32);vbe(4,0x41);
        if(vbe_read(1)!=800||vbe_read(2)!=600||vbe_read(3)!=32||!(vbe_read(4)&1))continue;
        fb_base=bar&~15u;
        fb_mode=2;
        return;
    }
}

/* Both PS/2 IRQs remain masked. The regular timer drives polling. Never wait
 * indefinitely on machines with no 8042 or no attached device. */
static int ready(void){
    for(int i=0;i<20000;i++)if(!(in(0x64)&2))return 1;
    return 0;
}
static int issue(u16 port,u8 value){
    if(!ready())return 0;
    out(port,value);
    return 1;
}
static int take(int mouse){
    for(int i=0;i<20000;i++){
        u8 s=in(0x64);
        if(!(s&1))continue;
        u8 value=in(0x60);
        if(!(s&192)&&!!(s&32)==mouse)return value;
    }
    return -1;
}
static int start_device(int mouse){
    return (!mouse||issue(0x64,0xd4)) && issue(0x60,0xf4) && take(mouse)==0xfa;
}
static void input_init(void){
    if(in(0x64)==255||!issue(0x64,0xad)||!issue(0x64,0xa7))return;
    for(int i=0;i<64&&(in(0x64)&1);i++)(void)in(0x60);
    if(!issue(0x64,0x20))return;
    int config=take(0);
    if(config<0||!issue(0x64,0x60)||!issue(0x60,(config|0x40)&~0x33))return;
    if(issue(0x64,0xae))ps2_keys=start_device(0);
    if(issue(0x64,0xa8))ps2_mouse=start_device(1);
}
unsigned *screen_init(void){
    input_init();
    if(!fb_mode)qemu_display();
    if(!fb_mode)return 0;
    /* Map only these MMIO pages at 5 GiB, supervisor RW, NX and uncached
       (PCD|PWT using the default PAT). No change to code or user mappings. */
    for(int i=0;i<(FB_BYTES+PAGE-1)/PAGE;i++)
        fb_pt[i]=(fb_base+(u64)i*PAGE)|PRESENT|WRITE|NX|24;
    fb_pd[0]=(uptr)fb_pt|3;
    fb_pd[1]=(uptr)(fb_pt+512)|3;
    pdpt[5]=(uptr)fb_pd|3;
    __asm__ volatile("mov %0,%%cr3"::"r"((uptr)pml4):"memory");
    return (unsigned *)(uptr)FB_VIRTUAL;
}

static int key(u8 scan){
    static int extended,shift,caps;
    static const char plain[]="\0\0331234567890-=\b\tqwertyuiop[]\r\0asdfghjkl;'\x60\0\\zxcvbnm,./\0*\0 ";
    static const char upper[]="\0\033!@#$%^&*()_+\b\tQWERTYUIOP{}\r\0ASDFGHJKL:\"~\0|ZXCVBNM<>?\0*\0 ";
    if(scan==0xe0){extended=1;return 0;}
    if(extended){extended=0;return scan==28?13:0;}
    if(scan==42||scan==54){shift|=scan==42?1:2;return 0;}
    if(scan==170||scan==182){shift&=scan==170?2:1;return 0;}
    if(scan==58){caps^=1;return 0;}
    if(scan>=sizeof(plain))return 0;
    int letter=plain[scan]>='a'&&plain[scan]<='z';
    return (!!shift ^ (caps&&letter))?upper[scan]:plain[scan];
}
static int clip(int x,int max){return x<0?0:x>max?max:x;}

int input_poll(int *x,int *y,int *buttons){
    static int mx=400,my=300,part;
    static u8 packet[3];
    for(int i=0;i<24;i++){
        u8 s=in(0x64);
        if(!(s&1)||s==255)break;
        u8 b=in(0x60);
        if(s&192){part=0;continue;}
        if(!(s&32)){
            int ascii=key(b);
            if(ascii)return ascii;
        }else if(ps2_mouse){
            if(!part&&!(b&8))continue;
            packet[part++]=b;
            if(part!=3)continue;
            part=0;
            if(packet[0]&192)continue;
            mx=clip(mx+packet[1]-((packet[0]&16)?256:0),799);
            my=clip(my-packet[2]+((packet[0]&32)?256:0),599);
            *x=mx;*y=my;*buttons=packet[0]&7;
            return -1;
        }
    }
    return 0;
}
void display_report(void){
    int info[]={fb_mode,ps2_keys,ps2_mouse};
    vals("DISPLAY",info,3);
}

void display_protection(void){
    int errors[]={0,0};
    if(fb_mode){
        u64 old=*entry(code_page);
        unsigned size=generated_bytes;
        memcpy(backup,code_page,PAGE);
        u8 check[12]={0x48,0xb8};
        for(int i=0;i<2;i++){
            u64 addr=FB_VIRTUAL+(i?FB_BYTES-4:0);
            memcpy(check+2,&addr,8);
            check[10]=0x89;check[11]=0;
            seal_code(check,sizeof(check));
            int rc=run_code();
            errors[i]=rc==1&&last_ring==3&&last_address==addr?(int)last_error:-1;
        }
        code_perm(PRESENT|WRITE|NX);memcpy(code_page,backup,PAGE);
        set_page(code_page,old);generated_bytes=size;
    }
    vals("FRAMEBUFFER_PROTECTION",errors,2);
}
