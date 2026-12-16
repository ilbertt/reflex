/* Included in terminal.c on the privileged side. COM2 is a point-to-point
   stream on a private QEMU socket. COM1 remains the human legacy console. */
#include "abi/vm.h"
extern int live25_disk_present(void);
extern int live25_disk_load(void *,int,int);
extern int live25_disk_save(const void *,int);
static int live_load(void *dest,int bytes,int prior){
    return live25_disk_load(dest,bytes,prior);
}
static int live_save(const void *src,int bytes){
    return live25_disk_save(src,bytes);
}
extern void live25_diag(int *);
#include "live_core.h"
#include "paint25.inc"

enum { PORT24=0x2f8, MAGIC24=0x35325852, COUNT24=4096 };
static struct {
    int available,active,rx,limit,tx,pending;
    unsigned match;
    u64 deadline,tick;
    int request[COUNT24+2],response[8192+2];
} uart25;
_Static_assert(sizeof(int)==4,"live words are 32-bit");

static unsigned char uart25_in(int index){
    unsigned char byte;
    __asm__ volatile("inb %1,%0":"=a"(byte):"d"((u16)(PORT24+index)):"memory");
    return byte;
}
static void uart25_out(int index,unsigned char byte){
    __asm__ volatile("outb %0,%1"::"a"(byte),"d"((u16)(PORT24+index)):"memory");
}
static void uart25_init(void){
    if(live25_disk_present()){
        int query[]={0,0,0};
        int n=live_request(query,3,uart25.response);
        if(n>0&&!uart25.response[0]){
            uart25.active=1;
            uart25.tick=ticks()+1000*tsc_ms;
            live25_paint();
        }
    }
    if(uart25_in(5)==255)return;
    uart25_out(3,3);
    uart25_out(1,0); /* polling, no new IRQ ownership */
    uart25_out(3,128);
    uart25_out(0,1);
    uart25_out(1,0);
    uart25_out(3,3);
    uart25_out(2,7); /* enable FIFOs and clear pre-boot bytes */
    uart25_out(4,3);
    uart25.available=1;
}
static void uart25_reset(void){
    uart25.rx=uart25.limit=0;
    uart25.match=0;
}
static void uart25_receive(unsigned char byte){
    if(!uart25.rx){
        uart25.match=(uart25.match>>8)|((unsigned)byte<<24);
        if(uart25.match==MAGIC24){
            uart25.request[0]=MAGIC24;
            uart25.rx=4;
        }
        return;
    }
    ((u8 *)uart25.request)[uart25.rx++]=byte;
    if(uart25.rx==8){
        unsigned n=uart25.request[1];
        if(!n||n>COUNT24){uart25_reset();return;}
        uart25.limit=8+4*n;
    }
    if(uart25.rx==uart25.limit){
        int n=live_request(uart25.request+2,uart25.request[1],uart25.response+2);
        uart25_reset();
        if(n<1||n>8192)return;
        uart25.response[0]=MAGIC24;
        uart25.response[1]=n;
        uart25.tx=0;
        uart25.pending=8+4*n;
        if(!uart25.active){
            uart25.active=1;
            uart25.tick=ticks()+1000*tsc_ms;
        }
        live25_paint();
    }
}

static int uart25_busy(void){
    return uart25.tx<uart25.pending||uart25.rx!=0;
}
static void uart25_poll(void){
    u64 now=ticks();
    if(uart25.active&&now>=uart25.tick){
        uart25.tick=now+1000*tsc_ms;
        live_tick();
        live25_paint();
    }
    if(!uart25.available)return;
    if(uart25.rx&&now>=uart25.deadline)uart25_reset();
    /* At most one request per poll and never wait for the rest of a
       frame. QEMU back-pressures input when the receive FIFO is full. */
    if(uart25.tx==uart25.pending){
        for(int i=0;i<256;i++){
            int status=uart25_in(5);
            if(status&30){uart25_reset();uart25_out(2,3);break;}
            if(!(status&1))break;
            uart25.deadline=now+1500*tsc_ms;
            uart25_receive(uart25_in(0));
            if(uart25.pending>uart25.tx)break;
        }
    }
    for(int i=0;i<256&&uart25.tx<uart25.pending;i++){
        if(!(uart25_in(5)&32))break;
        uart25_out(0,((u8 *)uart25.response)[uart25.tx++]);
    }
}
