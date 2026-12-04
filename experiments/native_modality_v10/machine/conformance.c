/* Fixed test operands and graphs run only when /test is invoked. Save and restore
   the machine's live objects around the check (supervisor snapshot inside workspace.c). */
#include "platform.h"
#include "workspace.h"
void v10_snapshot(int restore);
void v10_workspace_check(void) {
    int passed=0,total=0,out;
    v10_snapshot(0);v10_reset();
    const struct v10_program add={3,{{1},{2},{6,0,1}}};
    const struct v10_program delta={3,{{1},{4},{6,0,1}}};
    const struct v10_program mul={3,{{1},{2},{8,0,1}}};
    const struct v10_program comp={3,{{1},{2},{12,0,0,1}}};
    const struct v10_program fold={4,{{1},{3},{7,0,1},{6,2,1}}};
    const struct v10_program reduce={3,{{1},{3},{6,0,1}}};
    const struct v10_program choose={4,{{1},{2},{9,0,1},{11,2,1,0}}};
    int a=3, inputs[]={1,2,3}, overflow[]={2147483647,1};
#define CHECK(condition) do {total++;if(condition)passed++;}while(0)
    CHECK(v10_run(0,&a,1,0,0,&out)==HANDLE);
    CHECK(v10_trial(0,0,&add,5,7,0,0,&out)==0 && out==12 && v10_revision(0)==0);
    CHECK(v10_install(0,0,&add)==0);
    v10_remember(0,"test-cache");
    CHECK(!v10_cache_hit(0,"test-cache"));
    CHECK(!v10_run(0,&a,1,3,0,&out) && v10_cache_hit(0,"test-cache"));
    CHECK(!v10_trial(0,1,&mul,7,-4,0,0,&out) && out==-28 && v10_revision(0)==1);
    CHECK(!v10_trial(0,1,&delta,3,0,0,41,&out) && out==44);
    CHECK(!v10_run(0,&a,1,3,0,&out) && out==6 && v10_cache_hit(0,"test-cache"));

    for(int x=-4;x<5;x++)for(int y=-4;y<5;y++)CHECK(!v10_run(0,&x,1,y,0,&out)&&out==x+y);
    CHECK(!v10_run(0,&a,1,4,0,&out)&&out==7);
    CHECK(v10_install(0,0,&mul)==STALE);
    struct v10_program wrong=add;wrong.rows[2][1]=3;
    CHECK(v10_install(0,1,&wrong)==HANDLE);
    wrong=choose;wrong.rows[3][1]=0;CHECK(v10_install(0,1,&wrong)==TYPE);
    wrong=add;wrong.n=17;CHECK(v10_install(0,1,&wrong)==QUOTA);
    CHECK(v10_install(0,1,&delta)==0);
    CHECK(!v10_run(0,&a,1,0,0,&out)&&out==10);
    CHECK(v10_install(1,0,&comp)==0);
    CHECK(!v10_run(1,&a,1,0,0,&out)&&out==13);
    CHECK(!v10_run(0,&a,1,0,0,&out)&&out==13);
    CHECK(!v10_run(1,&a,1,0,0,&out)&&out==16);
    CHECK(!v10_install(0,2,&mul));
    CHECK(v10_run(1,&a,1,0,0,&out)==STALE);
    int big=2147483647;
    v10_remember(0,"test-overflow-cache");
    CHECK(!v10_cache_hit(0,"test-overflow-cache"));
    CHECK(v10_run(0,&big,1,2,0,&out)==V10_OVERFLOW);
    CHECK(!v10_cache_hit(0,"test-overflow-cache"));
    CHECK(v10_trial(0,3,&mul,big,3,0,0,&out)==V10_OVERFLOW && !v10_cache_hit(0,"test-overflow-cache"));

    CHECK(!v10_install(0,3,&delta)&&!v10_run(0,&a,1,0,0,&out)&&out==16);
    CHECK(!v10_install(2,0,&reduce)&&!v10_run(2,inputs,3,0,1,&out)&&out==6);
    CHECK(v10_run(2,overflow,2,0,1,&out)==V10_OVERFLOW);
    CHECK(!v10_install(2,1,&delta)&&!v10_run(2,&a,1,0,0,&out)&&out==9);
    CHECK(!v10_install(2,2,&fold)&&!v10_run(2,inputs,3,0,1,&out)&&out==3);
    CHECK(!v10_install(0,4,&choose));
    for(int x=-5;x<6;x++)for(int y=-5;y<6;y++)CHECK(!v10_run(0,&x,1,y,0,&out)&&out==(x<y?y:x));
    CHECK(v10_install(0,5,&comp)==HANDLE);
    CHECK(!v10_install(1,1,&comp));
    wrong=comp;wrong.rows[2][1]=1;CHECK(v10_install(2,3,&wrong)==HANDLE);
    v10_snapshot(1);
    int result[]={passed,total};
    vals("WORKSPACE_CHECK",result,2);
}
