/* Extension words are stored under the same CRC as the table and graph. */
struct state26 {
    int receipt, committed;
    int allocated, cell[8];
    int objective[4][66]; /* mask, active byte count, packed ASCII intention */
    unsigned char names[4][16];
};
_Static_assert(sizeof(struct state26)==291*4,"state observation layout");
struct worker26 {
    int phase, remaining, completed, value, error, fuel;
    int op, operand;
};
static struct worker26 jobs26[2];
