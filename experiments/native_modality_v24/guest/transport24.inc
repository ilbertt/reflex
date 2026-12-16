/* Included in terminal.c on the privileged side. COM2 is a point-to-point
   stream on a private QEMU socket. COM1 remains the human legacy console. */
#include "abi/vm.h"
extern int live24_disk_present(void);
extern int live24_disk_load(void *,int,int);
extern int live24_disk_save(const void *,int);
static int live_load(void *dest,int bytes,int prior){
    return live24_disk_load(dest,bytes,prior);
}
static int live_save(const void *src,int bytes){
    return live24_disk_save(src,bytes);
}
#include "live_core.h"
#include "paint24.inc"

enum { PORT24=0x2f8, MAGIC24=0x34325852, COUNT24=4096 };
static struct {
    int available,active,rx,limit,tx,pending;
    unsigned match;
    u64 deadline,tick;
    int request[COUNT24+2],response[COUNT24+2];
} uart24;
_Static_assert(sizeof(int)==4,"live words are 32-bit");

static unsigned char uart24_in(int index){
    unsigned char byte;
    __asm__ volatile("inb %1,%0":"=a"(byte):"d"((u16)(PORT24+index)):"memory");
    return byte;
}
static void uart24_out(int index,unsigned char byte){
    __asm__ volatile("outb %0,%1"::"a"(byte),"d"((u16)(PORT24+index)):"memory");
}
static void uart24_init(void){
    if(live24_disk_present()){
        int query[]={0,0,0};
        int n=live_request(query,3,uart24.response);
        if(n>0&&!uart24.response[0]){
            uart24.active=1;
            uart24.tick=ticks()+1000*tsc_ms;
            live24_paint();
        }
    }
    if(uart24_in(5)==255)return;
    uart24_out(3,3);
    uart24_out(1,0); /* polling, no new IRQ ownership */
    uart24_out(3,128);
    uart24_out(0,1);
    uart24_out(1,0);
    uart24_out(3,3);
    uart24_out(2,7); /* enable FIFOs and clear pre-boot bytes */
    uart24_out(4,3);
    uart24.available=1;
}
static void uart24_reset(void){
    uart24.rx=uart24.limit=0;
    uart24.match=0;
}
static void uart24_receive(unsigned char byte){
    if(!uart24.rx){
        uart24.match=(uart24.match>>8)|((unsigned)byte<<24);
        if(uart24.match==MAGIC24){
            uart24.request[0]=MAGIC24;
            uart24.rx=4;
        }
        return;
    }
    ((u8 *)uart24.request)[uart24.rx++]=byte;
    if(uart24.rx==8){
        unsigned n=uart24.request[1];
        if(!n||n>COUNT24){uart24_reset();return;}
        uart24.limit=8+4*n;
    }
    if(uart24.rx==uart24.limit){
        int n=live_request(uart24.request+2,uart24.request[1],uart24.response+2);
        uart24_reset();
        if(n<1||n>COUNT24)return;
        uart24.response[0]=MAGIC24;
        uart24.response[1]=n;
        uart24.tx=0;
        uart24.pending=8+4*n;
        if(!uart24.active){
            uart24.active=1;
            uart24.tick=ticks()+1000*tsc_ms;
        }
        live24_paint();
    }
}

static int uart24_busy(void){
    return uart24.tx<uart24.pending||uart24.rx!=0;
}
static void uart24_poll(void){
    u64 now=ticks();
    if(uart24.active&&now>=uart24.tick){
        uart24.tick=now+1000*tsc_ms;
        live_tick();
        live24_paint();
    }
    if(!uart24.available)return;
    if(uart24.rx&&now>=uart24.deadline)uart24_reset();
    /* At most one request per poll and never wait for the rest of a
       frame. QEMU back-pressures input when the receive FIFO is full. */
    if(uart24.tx==uart24.pending){
        for(int i=0;i<256;i++){
            int status=uart24_in(5);
            if(status&30){uart24_reset();uart24_out(2,3);break;}
            if(!(status&1))break;
            uart24.deadline=now+1500*tsc_ms;
            uart24_receive(uart24_in(0));
            if(uart24.pending>uart24.tx)break;
        }
    }
    for(int i=0;i<256&&uart24.tx<uart24.pending;i++){
        if(!(uart24_in(5)&32))break;
        uart24_out(0,((u8 *)uart24.response)[uart24.tx++]);
    }
}
