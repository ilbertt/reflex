"""Offline v21 benchmark steward. Exclude from generation, retrieval and fitting."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

from reflex.graph import lower
from ..native_modality_v17.corpus.build import engines
from ..native_modality_v18.bench import block, branch, func, jump, scan, simple
from ..native_modality_v19.bench import canonical, pad
from ..native_modality_v19.verify import relabel
from ..native_modality_v20.corpus import topology
from ..native_modality_v20.text_judge import body, run as interpret


# These manual programs and conventional references are private witnesses.
# They are never candidate constructors. JZ takes its first successor on zero.
def goal(family, request, paraphrase, reference, graph):
    source = "def solve(xs, s):\n    "+reference.replace("\n","\n    ")
    return family, request, paraphrase, source, pad(graph)


def finish(slot, save=False):
    return ([(4,slot)] if save else []) + [(13,slot)]


def endpoint(last, empty, save):
    return simple((2,1,0), *branch(1,(1,),(2,0,1)),
                  *block(1), empty, *finish(0,save),
                  *block(2,1,0), (5,2,int(last)), (7,3,1,2) if last else (11,3,2),
                  (18,4,0,3), *finish(4,save))


def first(test, index=False, save=False, fallback=-1):
    # test computes handle 5 from x=3, state=4 and index=1.
    return simple((5,1,0), *jump(1,0,1), *block(1,1,0),
                  (2,2,0), (9,3,1,2), *branch(3,(3,),(2,0,1)),
                  *block(2,1,0), (18,3,0,1), (3,4), *test, (5,6,1), (6,7,1,6),
                  *branch(5,(1,0,7),(4,1 if index else 3)),
                  *block(3), (5,0,fallback), *finish(0,save),
                  *block(4,0), *finish(0,save))


def until(stop, body_ops, result, save=False, state=False):
    # The stop predicate precedes evaluation of the term, even on overflow.
    return simple((5,1,0), (3,2) if state else (5,2,0), *jump(1,0,1,2),
                  *block(1,1,0,0), (2,3,0), (9,4,1,3),
                  *branch(4,(4,2),(2,0,1,2)), *block(2,1,0,0),
                  (18,3,0,1), (3,4), (5,5,0), *stop,
                  *branch(6,(3,0,1,2,3,4),(4,2)), *block(3,1,0,0,0,0),
                  (5,5,1), (6,6,1,5), *body_ops, *jump(1,0,6,result),
                  *block(4,0), *finish(0,save))


def paired(updates, tail, start=(5,2,0)):
    # Loop carries a,b=2,3. Body defines x=4, zero=5, one=6, s=7, i'=8.
    # Updates define new a=9, b=10. Tail receives a=0,b=1.
    return simple((5,1,0), start, *jump(1,0,1,2,1),
                  *block(1,1,0,0,0), (2,4,0), (9,5,1,4),
                  *branch(5,(3,2,3),(2,0,1,2,3)), *block(2,1,0,0,0),
                  (18,4,0,1), (5,5,0), (5,6,1), (3,7), (6,8,1,6),
                  *updates, *jump(1,0,8,9,10), *block(3,0,0), *tail)


def familiar():
    yield goal("scalar","Report how many more readings there are than the saved number.",
               "Deduct state from the list length and leave state alone.",
               "return len(xs)-s,s", simple((2,1,0),(3,2),(7,3,1,2),(13,3)))
    yield goal("scalar","Save twice the list size plus one and report it.",
               "Allocate two slots per item and one extra. Return and remember the slot count.",
               "n=2*len(xs)+1\nreturn n,n",
               simple((2,1,0),(6,2,1,1),(5,3,1),(6,4,2,3),*finish(4,True)))
    yield goal("conditional","Report whichever is greater, the saved number or the reading count.",
               "Give me the list size floored at state without writing back.",
               "return max(s,len(xs)),s",
               simple((2,1,0),(3,2),(9,3,1,2),*branch(3,(1,1),(2,2)),
                      *block(1,0),(13,0),*block(2,0),(13,0)))
    yield goal("conditional","If there are no entries report state. Otherwise save and report the list length.",
               "Set the saved value to the count only on a nonempty batch, then read it out.",
               "n=len(xs) if xs else s\nreturn n,n",
               simple((2,1,0),*branch(1,(1,),(2,1)),*block(1),(3,0),(13,0),
                      *block(2,0),*finish(0,True)))
    yield goal("endpoints","Read the first sample, using minus one if there are no samples.",
               "Give the leading element or -1 on empty input. Preserve state.",
               "return xs[0] if xs else -1,s",endpoint(False,(5,0,-1),False))
    yield goal("endpoints","Return and store the last reading. On empty input keep and return state.",
               "Remember the newest element when one exists and report the resulting saved value.",
               "v=xs[-1] if xs else s\nreturn v,v",endpoint(True,(3,0),True))
    yield goal("fold","Start at negative one and add all readings in order.",
               "Calculate the running sum with an initial offset of -1, keeping storage unchanged.",
               "v=-1\nfor x in xs:\n    v+=x\nreturn v,s",
               scan([(6,6,2,4)],6,initial=(5,2,-1)))
    yield goal("fold","Multiply the stored number successively by each reading and save and return the product.",
               "Using state as the seed, fold the list by multiplication. Keep the final value and show it.",
               "v=s\nfor x in xs:\n    v*=x\nreturn v,v",
               scan([(8,6,2,4)],6,initial=(3,2),remember=True))
    yield goal("selective","Count readings strictly greater than the saved level.",
               "How often is the threshold in state exceeded? Leave it unchanged.",
               "return sum(1 for x in xs if x>s),s",
               scan([(3,6),(9,7,6,4),(6,8,2,7)],8))
    yield goal("selective","Return and save the total of readings below the original state.",
               "Add the values strictly under the stored threshold and write back the sum you report.",
               "v=sum(x for x in xs if x<s)\nreturn v,v",
               scan([(3,6),(9,7,4,6),(8,8,4,7),(6,9,2,8)],9,remember=True))
    yield goal("prefix","Report the number of readings before the first zero or the whole length if none.",
               "How long is the initial run of nonzero elements?",
               "n=0\nfor x in xs:\n    if x==0: break\n    n+=1\nreturn n,s",
               until([(10,6,3,5)],[(6,7,2,5)],7))
    yield goal("prefix","Before the first zero, add each reading to state. Save and return the resulting balance.",
               "Starting at the stored balance, accumulate the nonzero prefix and commit the answer.",
               "for x in xs:\n    if not x: break\n    s+=x\nreturn s,s",
               until([(10,6,3,5)],[(6,7,2,3)],7,True,True))
    yield goal("first","Find the first value larger than state or return minus one.",
               "Show the earliest reading over the saved limit. Default to -1.",
               "for x in xs:\n    if x>s: return x,s\nreturn -1,s",first([(9,5,4,3)]))
    yield goal("first","Save and return the first zero-based position matching the original state or -1.",
               "Search for the saved number. Replace it with the earliest index, or minus one if absent, and report that.",
               "for i,x in enumerate(xs):\n    if x==s: return i,i\nreturn -1,-1",
               first([(10,5,4,3)],True,True))
    yield goal("coupled","Report the sum of all inclusive running totals, starting at zero.",
               "Add up the prefix sums of every nonempty prefix, retaining the saved value.",
               "a=0\nb=0\nfor x in xs:\n    a+=x\n    b+=a\nreturn b,s",
               paired([(6,9,2,4),(6,10,3,9)],[(13,1)]))
    yield goal("coupled","Total the readings and independently count the positive ones. Return the total and save the count.",
               "Show the sum of the list while replacing state with the number strictly above zero.",
               "a=0\nb=0\nfor x in xs:\n    a+=x\n    b+=int(x>0)\nreturn a,b",
               paired([(6,9,2,4),(9,11,5,4),(6,10,3,11)],[(4,1),(13,0)]))

def twice_call(before, after, save=False):
    # 1 and 2 are separate scalar functions, each transformation sets 3.
    return simple((3,1),(12,2,1,1),(12,3,2,2),*finish(3,save),
                  *func(1,0),*before,(13,3),*func(2,0),*after,(13,3))


def composed():
    yield goal("composed","Sum each reading times its distance from the end, counting the last as one. Save and report.",
               "Use descending weights from the list size down to one. Store and return the weighted sum.",
               "v=sum(x*(len(xs)-i) for i,x in enumerate(xs))\nreturn v,v",
               scan([(2,6,0),(7,7,6,1),(8,8,7,4),(6,9,2,8)],9,remember=True))
    yield goal("composed","Sum the squares of the differences of each reading from state. Leave state intact.",
               "For each value subtract the saved baseline, square the deviation and add it to the output.",
               "return sum((x-s)*(x-s) for x in xs),s",
               scan([(3,6),(7,7,4,6),(8,8,7,7),(6,9,2,8)],9))
    yield goal("composed","Subtract each reading's square from state in sequence. Report without saving.",
               "Return the remainder after debiting squared entries one at a time from the original stored amount.",
               "v=s\nfor x in xs:\n    v-=x*x\nreturn v,s",
               scan([(8,6,4,4),(7,7,2,6)],7,initial=(3,2)))
    yield goal("composed","From one, double the running result then add each reading. Save and report.",
               "Start at 1. For every item replace the running value by twice itself plus the item. Persist the answer.",
               "v=1\nfor x in xs:\n    v=2*v+x\nreturn v,v",
               scan([(6,6,2,2),(6,7,6,4)],7,initial=(5,2,1),remember=True))
    yield goal("composed","Total differences from state before the first zero, computing reading minus state.",
               "Until zero appears, add the offsets of observed values from the stored baseline.",
               "a=0\nfor x in xs:\n    if x==0: break\n    a+=x-s\nreturn a,s",
               until([(10,6,3,5)],[(7,7,3,4),(6,8,2,7)],8))
    yield goal("composed","Add squared indices before encountering the stored value. Save and report. Indices start at zero.",
               "Sum i times i for positions strictly before the first state match. Use zero-based indices. Commit the answer.",
               "a=0\nfor i,x in enumerate(xs):\n    if x==s: break\n    a+=i*i\nreturn a,a",
               until([(10,6,3,4)],[(8,7,1,1),(6,8,2,7)],8,True))
    yield goal("composed","Sum the original zero-based positions before the first entry above state.",
               "Stop when a reading beats the saved value. Add up the preceding indices starting with zero.",
               "a=0\nfor i,x in enumerate(xs):\n    if x>s: break\n    a+=i\nreturn a,s",
               until([(9,6,4,3)],[(6,7,2,1)],7))
    yield goal("composed","Starting at state, subtract one per item before the first negative and report the remainder.",
               "Decrement a copy of the saved number for each leading nonnegative item. Return it without saving.",
               "v=s\nfor x in xs:\n    if x<0: break\n    v-=1\nreturn v,s",
               until([(9,6,3,5)],[(7,7,2,5)],7,False,True))
    yield goal("composed","Count negative values and independently sum readings. Return the count and save the total.",
               "Show how many entries fall below zero and store the sum of all entries.",
               "a=0\nb=0\nfor x in xs:\n    a+=int(x<0)\n    b+=x\nreturn a,b",
               paired([(9,11,4,5),(6,9,2,11),(6,10,3,4)],[(4,1),(13,0)]))
    yield goal("composed","Add the running total before each reading to a second total. Save the final reading sum and return the second total.",
               "Sum all proper prefix sums, including zero for an empty prefix, and store the grand total.",
               "a=0\nb=0\nfor x in xs:\n    b+=a\n    a+=x\nreturn b,a",
               paired([(6,10,3,2),(6,9,2,4)],[(4,0),(13,1)]))
    yield goal("composed","From state, deduct each item. Add the new balance after each deduction to a tally. Report the tally and save the last balance.",
               "Decrease the saved balance by successive readings. Total the updated balances for output and retain the ending balance.",
               "v=0\nfor x in xs:\n    s-=x\n    v+=s\nreturn v,s",
               paired([(7,9,2,4),(6,10,3,9)],[(4,0),(13,1)],(3,2)))
    yield goal("composed","Count elements exceeding their zero-based index and sum their indices. Return the count and store the index sum.",
               "Find readings strictly above their positions numbered from zero. Report how many and remember the total of those positions.",
               "n=0\nz=0\nfor i,x in enumerate(xs):\n    if i<x:\n        n+=1\n        z+=i\nreturn n,z",
               paired([(9,11,1,4),(6,9,2,11),(8,12,1,11),(6,10,3,12)],[(4,1),(13,0)]))
    square=[(8,3,0,0)]
    twice=[(6,3,0,0)]
    shift=[(5,1,1),(6,3,0,1)]
    negate=[(5,1,0),(7,3,1,0)]
    yield goal("composed","Increase the saved number by one, square the result, then save and report it.",
               "Compute the square of the successor of state. Write back the value you show.",
               "v=(s+1)*(s+1)\nreturn v,v",twice_call(shift,square,True))
    yield goal("composed","Report the negative of the saved number squared, leaving it stored as before.",
               "First square state and then negate that square for display only.",
               "return -(s*s),s",twice_call(square,negate))
    yield goal("composed","Double state before adding one. Report without saving.",
               "Return one more than twice the stored number, retaining that number.",
               "return 2*s+1,s",twice_call(twice,shift))
    yield goal("composed","Square the saved amount then double that square. Store and return.",
               "Replace state by two times its square and show the result.",
               "v=s*s\nreturn v+v,v+v",twice_call(square,twice,True))

def two_exits(test1,test2,update,save=False):
    # First sentinel returns directly. Second exit transfers to normal epilogue.
    return simple((5,1,0),*jump(1,0,1,1),
                  *block(1,1,0,0),(2,3,0),(9,4,1,3),*branch(4,(6,2),(2,0,1,2)),
                  *block(2,1,0,0),(18,3,0,1),(3,4),(5,5,0),test1,
                  *branch(6,(3,0,1,2,3),(4,2)),*block(4,0),*finish(0,save),
                  *block(3,1,0,0,0),(3,4),(5,5,0),test2,
                  *branch(6,(5,0,1,2,3),(6,2)),*block(5,1,0,0,0),
                  (5,4,1),(6,5,1,4),update,*jump(1,0,5,6),
                  *block(6,0),*finish(0,save))


def dispatch(choose,yes,no,save=False):
    # Branch to one of two independently looping functions.
    graph=simple((3,1),(5,2,0),(2,3,0),choose,*branch(4,(1,0),(2,0)),
                 *block(1,1),(12,1,1,0),*finish(1,save),
                 *block(2,1),(12,1,2,0),*finish(1,save))
    for j,ops in enumerate([no,yes],1):
        f=scan(ops,7)
        f[0]=(22,j,1)
        graph.extend(f)
    return graph


def second(target,predicate,index=False,save=False):
    # One full pass (function 1) computes the threshold. Another finds the first hit.
    method=scan(target,7)
    method[0]=(22,1,1)
    return simple((12,1,1,0),(5,2,0),*jump(1,0,2,1),
                  *block(1,1,0,0),(2,3,0),(9,4,1,3),*branch(4,(3,),(2,0,1,2)),
                  *block(2,1,0,0),(18,3,0,1),predicate,(5,5,1),(6,6,1,5),
                  *branch(4,(1,0,6,2),(4,1 if index else 3)),
                  *block(3),(5,0,-1),*finish(0,save),*block(4,0),*finish(0,save),*method)


def pair_search(test,result,save=False):
    # Iterate all j<i. An inner branch may return immediately.
    return simple((5,1,1),*jump(1,0,1),*block(1,1,0),(2,2,0),(9,3,1,2),
                  (5,4,0),*branch(3,(6,),(2,0,1,4)),
                  *block(2,1,0,0),(9,3,2,1),*branch(3,(3,0,1),(4,0,1,2)),
                  *block(3,1,0),(5,2,1),(6,3,1,2),*jump(1,0,3),
                  *block(4,1,0,0),(18,3,0,1),(18,4,0,2),*test,(5,6,1),(6,7,2,6),
                  *branch(5,(2,0,1,7),(5,result)),
                  *block(5,0),*finish(0,save),*block(6),(5,0,-1),*finish(0,save))


def unfamiliar():
    zero=(10,6,3,5)
    match=(10,6,3,4)
    negative=(9,6,3,5)
    below=(9,6,3,4)
    higher=(9,6,4,3)
    yield goal("double_exit","Sum entries until a zero or a state match, excluding the stopping entry.",
               "Add readings only while each differs from both zero and the saved value.",
               "a=0\nfor x in xs:\n    if x==0 or x==s: break\n    a+=x\nreturn a,s",
               two_exits(zero,match,(6,6,2,3)))
    yield goal("double_exit","Save and return how many entries precede either a negative or a match to initial state.",
               "Count the initial nonnegative readings unequal to the saved number. Store and display that count.",
               "a=0\nfor x in xs:\n    if x<0 or x==s: break\n    a+=1\nreturn a,a",
               two_exits(negative,match,(6,6,2,4),True))
    yield goal("double_exit","Subtract entries one by one from zero. Stop before a zero or a value above state.",
               "Until reaching zero or exceeding the saved threshold, deduct readings from an initially empty balance.",
               "a=0\nfor x in xs:\n    if x==0 or x>s: break\n    a-=x\nreturn a,s",
               two_exits(higher,zero,(7,6,2,3)))
    yield goal("double_exit","Sum the zero-based indices strictly before a zero or a reading below state. Store and return.",
               "Accumulate positions starting at zero as long as readings are nonzero and at least state. Commit and show the total.",
               "a=0\nfor i,x in enumerate(xs):\n    if x<s or x==0: break\n    a+=i\nreturn a,a",
               two_exits(below,zero,(6,6,2,1),True))
    total=[(6,7,2,4)]
    squares=[(8,6,4,4),(6,7,2,6)]
    positives=[(9,6,5,4),(6,7,2,6)]
    negatives=[(9,6,4,5),(6,7,2,6)]
    yield goal("fork_scans","If state is negative, count positive readings. Otherwise sum all readings.",
               "A stored value below zero requests the positive count. For any other state report the total.",
               "return (sum(x>0 for x in xs) if s<0 else sum(xs)),s",
               dispatch((9,4,1,2),positives,total))
    yield goal("fork_scans","If state equals list size, sum squares. Otherwise count negatives. Save and report whichever applies.",
               "When the stored count matches the batch length return its squared energy, else the negative count. Store the answer.",
               "v=sum(x*x for x in xs) if len(xs)==s else sum(x<0 for x in xs)\nreturn v,v",
               dispatch((10,4,1,3),squares,negatives,True))
    yield goal("fork_scans","On a list longer than state, count negatives. On any other list, count positives.",
               "If the saved number is below the list size report how many entries are negative, else how many are positive.",
               "return (sum(x<0 for x in xs) if s<len(xs) else sum(x>0 for x in xs)),s",
               dispatch((9,4,1,3),negatives,positives))
    yield goal("fork_scans","Store and return the sum if state is zero, otherwise the sum of squares.",
               "A zero setting requests the total. A nonzero setting requests total squared energy. Write back the result.",
               "v=sum(xs) if s==0 else sum(x*x for x in xs)\nreturn v,v",
               dispatch((10,4,1,2),total,squares,True))
    yield goal("two_pass_find","Return the first reading equal to the sum of all readings or minus one.",
               "Compute the full sum before looking for a reading matching it. Return the matching value, else -1.",
               "a=sum(xs)\nfor x in xs:\n    if x==a: return x,s\nreturn -1,s",
               second(total,(10,4,2,3)))
    yield goal("two_pass_find","Save and report the first zero-based index with a reading above the total sum. Use -1 if absent.",
               "Total the entries first. Locate the earliest value exceeding that total. Store and show its index starting at zero or -1.",
               "a=sum(xs)\nfor i,x in enumerate(xs):\n    if x>a: return i,i\nreturn -1,-1",
               second(total,(9,4,2,3),True,True))
    yield goal("two_pass_find","Count negative readings. Return the earliest reading strictly below that count or -1.",
               "Find the first entry smaller than the list's negative count. Default to minus one.",
               "n=sum(x<0 for x in xs)\nfor x in xs:\n    if x<n: return x,s\nreturn -1,s",
               second(negatives,(9,4,3,2)))
    yield goal("two_pass_find","Return the first index matching a reading equal to the number of positive readings, or -1. Start at index zero.",
               "Count entries above zero. Search for that count among the values and show its earliest zero-based position or minus one.",
               "n=sum(x>0 for x in xs)\nfor i,x in enumerate(xs):\n    if x==n: return i,s\nreturn -1,s",
               second(positives,(10,4,3,2),True))
    yield goal("pair_search","Give the first zero-based index at which a previously seen reading repeats. Return minus one if none.",
               "What is the earliest position containing a duplicate of any earlier element? Use zero-based indices or -1.",
               "for i in range(len(xs)):\n    for j in range(i):\n        if xs[i]==xs[j]: return i,s\nreturn -1,s",
               pair_search([(10,5,3,4)],1))
    yield goal("pair_search","Store and report the earliest entry strictly smaller than at least one predecessor, or -1.",
               "Scan from left to right. Save and return the first reading with at least one larger predecessor. Use -1 if absent.",
               "for i in range(len(xs)):\n    for j in range(i):\n        if xs[i]<xs[j]: return xs[i],xs[i]\nreturn -1,-1",
               pair_search([(9,5,3,4)],3,True))
    yield goal("pair_search","Report the earliest entry exceeding at least one previous value, or minus one.",
               "Find the first reading for which some earlier reading is smaller. Return that value or -1.",
               "for i in range(len(xs)):\n    for j in range(i):\n        if xs[j]<xs[i]: return xs[i],s\nreturn -1,s",
               pair_search([(9,5,4,3)],3))
    yield goal("pair_search","Scan entries in order. Save and report the first index whose value plus some earlier value equals state, or -1. Try earlier indices in ascending order.",
               "Look for a pair adding to state. Check later positions first in increasing order then earlier ones from zero. Commit and show the second zero-based position or -1.",
               "for i in range(len(xs)):\n    for j in range(i):\n        if xs[j]+xs[i]==s: return i,i\nreturn -1,-1",
               pair_search([(6,8,4,3),(3,9),(10,5,8,9)],1,True))

def breach(cmp, result, save=False):
    # Terminate immediately on the first prefix satisfying the predicate.
    return simple((5,1,0),*jump(1,0,1,1),*block(1,1,0,0),
                  (2,3,0),(9,4,1,3),*branch(4,(3,),(2,0,1,2)),
                  *block(2,1,0,0),(18,3,0,1),(6,4,2,3),(3,5),cmp,
                  (5,7,1),(6,8,1,7),*branch(6,(1,0,8,4),(4,result)),
                  *block(3),(5,0,-1),*finish(0,save),*block(4,0),*finish(0,save))


def streak(predicate,save=False):
    return simple((5,1,0),*jump(1,0,1,1,1),
                  *block(1,1,0,0,0),(2,4,0),(9,5,1,4),*branch(5,(4,3),(2,0,1,2,3)),
                  *block(2,1,0,0,0),(18,4,0,1),(5,5,0),(3,6),predicate,
                  (5,8,1),(6,9,1,8),(6,10,2,8),(8,11,10,7),(9,12,3,11),
                  *branch(12,(1,0,9,11,3),(1,0,9,11,11)),
                  *block(4,0),*finish(0,save))


def latch(condition, result, save):
    # At each position the previous reading becomes a. Initially a is state.
    suffix = [(4,save),(13,result)] if save is not None else [(13,result)]
    return paired([(11,9,4),*condition,(6,10,3,11)],suffix,(3,2))


def draw(hi,save):
    # Carry high (or low) so far and largest deviation to current.
    cmp=(9,5,2,4) if hi else (9,5,4,2)
    sub=(7,5,2,4) if hi else (7,5,4,2)
    return simple((5,1,0),(3,2),*jump(1,0,1,2,1),
                  *block(1,1,0,0,0),(2,4,0),(9,5,1,4),*branch(5,(4,2,3),(2,0,1,2,3)),
                  *block(2,1,0,0,0),(18,4,0,1),cmp,(5,6,1),(6,7,1,6),
                  *branch(5,(3,0,7,2,3,4),(1,0,7,4,3)),
                  *block(3,1,0,0,0,0),sub,(9,6,3,5),
                  *branch(6,(1,0,1,2,3),(1,0,1,2,5)),
                  *block(4,0,0),(4,save),(13,1))


def new_families():
    yield goal("prefix_breach","Return the first zero-based index where the running sum exceeds state. Use -1 if never.",
               "Add entries from zero. At the first total strictly over the saved level, stop and show the current index from zero, else -1.",
               "a=0\nfor i,x in enumerate(xs):\n    a+=x\n    if a>s: return i,s\nreturn -1,s",
               breach((9,6,5,4),1))
    yield goal("prefix_breach","Store and return the first nonempty prefix sum below state or minus one if it never falls below.",
               "Start at zero. Stop when an update makes the total strictly less than the original saved value. Report and commit that total or -1.",
               "a=0\nfor x in xs:\n    a+=x\n    if a<s: return a,a\nreturn -1,-1",
               breach((9,6,4,5),4,True))
    yield goal("prefix_breach","Save and show the length of the shortest nonempty prefix with sum equal to state. Use -1 if absent.",
               "Accumulate entries until the running sum hits the saved amount. Remember the number consumed, or minus one if it misses. Return that number.",
               "a=0\nfor i,x in enumerate(xs):\n    a+=x\n    if a==s: return i+1,i+1\nreturn -1,-1",
               breach((10,6,4,5),8,True))
    yield goal("prefix_breach","Show the reading that first pushes the running sum strictly above state, or -1.",
               "Start summing at zero. If the saved level is exceeded, stop and return the last reading added. Otherwise give minus one.",
               "a=0\nfor x in xs:\n    a+=x\n    if a>s: return x,s\nreturn -1,s",
               breach((9,6,5,4),3))
    yield goal("longest_run","Return the length of the longest consecutive run of negative readings, default zero.",
               "How many adjacent readings below zero form the longest such stretch? Return zero if none.",
               "a=0\nb=0\nfor x in xs:\n    a=a+1 if x<0 else 0\n    b=max(a,b)\nreturn b,s",
               streak((9,7,4,5)))
    yield goal("longest_run","Save and report the longest unbroken count of readings over the original state. Start at zero.",
               "Measure the largest streak strictly above the saved limit. Store and return its length or zero.",
               "a=0\nb=0\nfor x in xs:\n    a=a+1 if x>s else 0\n    b=max(a,b)\nreturn b,b",
               streak((9,7,6,4),True))
    yield goal("longest_run","How many consecutive entries equal the saved number in the longest run? Return zero when absent.",
               "Find the longest contiguous sequence of matches to state and give its size, default zero.",
               "a=0\nb=0\nfor x in xs:\n    a=a+1 if x==s else 0\n    b=max(a,b)\nreturn b,s",
               streak((10,7,4,6)))
    yield goal("longest_run","Count the largest stretch of consecutive zero readings, default zero. Save and return.",
               "Remember and report how long the longest uninterrupted sequence of zeros lasts, or zero.",
               "a=0\nb=0\nfor x in xs:\n    a=a+1 if x==0 else 0\n    b=max(a,b)\nreturn b,b",
               streak((10,7,4,5),True))
    yield goal("adjacent_crossing","Starting with state as previous, count rises between successive values. Save the last value seen. Return the count.",
               "Count every reading strictly above its predecessor, using saved state before the first. Remember the newest reading if present.",
               "n=0\nfor x in xs:\n    n+=int(s<x)\n    s=x\nreturn n,s",
               latch([(9,11,2,4)],1,0))
    yield goal("adjacent_crossing","Count adjacent equal pairs, including the saved number immediately before the list. Save the count and show it.",
               "Prepend state then count comparisons of neighbors that are ties. Store and return that count.",
               "n=0\nfor x in xs:\n    n+=int(s==x)\n    s=x\nreturn n,n",
               latch([(10,11,2,4)],1,1))
    yield goal("adjacent_crossing","Count transitions from a negative previous reading to a positive one. Use state as previous and store the last reading if present.",
               "Report strict crossings from below zero to above zero between neighbors. The initial predecessor is state. Retain the final predecessor.",
               "n=0\nfor x in xs:\n    n+=int(s<0 and x>0)\n    s=x\nreturn n,s",
               latch([(9,12,2,5),(9,13,5,4),(8,11,12,13)],1,0))
    yield goal("adjacent_crossing","Count transitions from positive to negative using state as initial predecessor. Preserve state.",
               "How many strictly positive values are immediately followed by a negative one, with the saved number prepended?",
               "n=0\na=s\nfor x in xs:\n    n+=int(a>0 and x<0)\n    a=x\nreturn n,s",
               latch([(9,12,5,2),(9,13,4,5),(8,11,12,13)],1,None))
    yield goal("drawdown","Starting with state as the peak, track the maximum fall below the running peak. Return the fall and save the ending peak.",
               "Include the saved initial high. Report the largest gap down from a high so far, default zero, and keep the highest value seen.",
               "b=0\nfor x in xs:\n    s=max(x,s)\n    b=max(b,s-x)\nreturn b,s",draw(True,0))
    yield goal("drawdown","Track the largest rise above the running minimum initialized to state. Report the rise and save the final minimum.",
               "Use state as the initial low. Return the greatest climb from a low reached so far or zero. Remember the lowest point.",
               "b=0\nfor x in xs:\n    s=min(x,s)\n    b=max(b,x-s)\nreturn b,s",draw(False,0))
    yield goal("drawdown","Save and return the largest drop below any prior peak including the saved starting peak. Use zero for no drop.",
               "Prepend state. Find the maximum loss from a high so far, with zero as the floor. Persist and display that loss.",
               "b=0\nfor x in xs:\n    s=max(x,s)\n    b=max(b,s-x)\nreturn b,b",draw(True,1))
    yield goal("drawdown","Save and return the biggest rebound above a previous low. Treat state as the starting low and use zero if no rebound.",
               "Put the saved number first. Report the largest increase from the minimum seen so far, default zero, and store that increase.",
               "b=0\nfor x in xs:\n    s=min(x,s)\n    b=max(b,x-s)\nreturn b,b",draw(False,1))

def live_tasks():
    yield goal("scalar","For inventory labels allow three labels per item. Report the total label count.",
               "How many labels for a batch at three per row?",
               "return 3*len(xs),s",simple((2,1,0),(5,2,3),(8,3,1,2),(13,3)))
    yield goal("double_exit","For this shipment add changes until a zero or a negative change. Exclude that change.",
               "Sum only the leading positive inventory movements.",
               "v=0\nfor x in xs:\n    if x<=0: break\n    v+=x\nreturn v,s",
               two_exits((10,6,3,5),(9,6,3,5),(6,6,2,3)))
    yield goal("selective","For my expense log save and report the number of negative charges.",
               "Remember the count of entries below zero and show it.",
               "n=sum(x<0 for x in xs)\nreturn n,n",
               scan([(9,6,4,5),(6,7,2,6)],7,remember=True))
    yield goal("endpoints","Show the last temperature measurement. If the list is empty return zero.",
               "Give me the newest sample using zero as the default.",
               "return xs[-1] if xs else 0,s",endpoint(True,(5,0,0),False))
    yield goal("prefix","For a batch of meter readings total the values before the first zero.",
               "Add every measurement until reaching zero and return the sum.",
               "v=0\nfor x in xs:\n    if not x: break\n    v+=x\nreturn v,s",
               until([(10,6,3,5)],[(6,7,2,3)],7))
    yield goal("fold","For my stocktake add each inventory change to the saved balance. Store and return the final balance.",
               "Apply the entire batch in order to state and retain the resulting amount.",
               "for x in xs:\n    s+=x\nreturn s,s",
               scan([(6,6,2,4)],6,initial=(3,2),remember=True))
    yield goal("scalar","Change the item counter to remember and report the number of items.",
               "Update inventory tracking to store the list length and return it.",
               "return len(xs),len(xs)",simple((2,1,0),(4,1),(13,1)))
    yield goal("selective","Correct the expenses total. Report only the sum of strictly negative entries.",
               "Leave out all refunds and zero values and add only negative spending amounts.",
               "return sum(x for x in xs if x<0),s",
               scan([(9,6,4,5),(8,7,4,6),(6,8,2,7)],8))


def prerequisites():
    yield goal("scalar","How many inventory items were entered?",
               "Return the size of this inventory list.",
               "return len(xs),s",simple((2,1,0),(13,1)))
    yield goal("fold","Return the total of all entries in this expense log.",
               "Add up the signed entries from left to right.",
               "return sum(xs),s",scan([(6,6,2,4)],6))


HI, LO = 2147483647,-2147483648
PUBLIC = [([1,3,-1,0,2],3),([0,2,1,-2],2),([],5),([2,-2,-2,7],-2),
          ([4,1,-3,-1,0],1),([-3,1,0,1,-4],4)]
PROBES = [([HI,1,-1],3),([LO,-1,1],-3),([LO],LO),([HI],HI),([46341],0),
          ([0,0,0],0),([3,3,3],3),([-2,-2,-2,2,2,2],-1),([],HI),([-1],-1),
          ([4,3,2,1,4],0),([1,2,3,4,5],5)]
LIVE = [([2,-3,4,0],5),([],-2),([3,6,0,-1],1)]
EXTRA = [([-1],-1),([1,1,1],1),([HI,1,-1],3),([0,-3,2,2],2),([3,-2,4,5],-2),([LO,0],0)]


def encoded(data):
    return json.dumps(data,separators=(',',':'),allow_nan=False,sort_keys=True).encode()


def digest(data):
    return hashlib.sha256(encoded(data)).hexdigest()


def hidden(key,visible):
    tests = []
    def add(xs,s):
        if (xs,s) not in visible and (xs,s) not in tests:
            tests.append((xs,s))
    for s in [0,-1,1]:
        for xs in [[],[0],[1],[-1],[1,0],[1,1],[-1,1],[0,0],[-1,-1],[1,-1]]:
            add(xs,s)
    for xs,s in [([],LO),([HI],LO),([LO],HI),([HI,LO],-1),([LO,HI],1),
                 ([LO,-1,1,0],0),([HI,1,-1,0],1),([-46341,46340],LO),
                 ([LO,LO,HI],HI),([HI,HI,-1],LO),([HI,0,LO],HI),([0,HI,1],1),
                 ([65536,65536,0],2),([-3]*64,-3),([0]*64,5),(list(range(64)),60),
                 (list(range(63,-1,-1)),44),([1,-1]*32,0),([-3,3,-3,3,0,-2],3),
                 ([0,0,4,0,4,0,0,0],0),([2,2,2,2,-2],2),([1,2,1,3,1],4),
                 ([2,7,-3,9,4,0,7,11],5),([1]*32+[-1]*32,1)]:
        add(xs,s)
    rng=random.Random('reflex-21-secret/'+key)
    while len(tests)<96:
        xs=[rng.randint(-11,11) for _ in range(rng.randrange(1,65))]
        add(xs,rng.choice([rng.choice(xs),rng.randint(-8,8),LO,HI]))
    return tests


def record(cohort,spec):
    family,request,paraphrase,source,actions=spec
    key=digest(["R21",request])[:16]
    live=cohort in ("guest","setup")
    public,probes=(LIVE,EXTRA) if live else (PUBLIC,PROBES)
    ref=body(source)
    def labels(group):
        cases=[]
        for xs,s in group:
            rc,y,t,after=interpret(ref,xs,s)
            assert after==xs and rc in (0,6) and (not rc or s==t)
            cases.append([xs,s,None if rc else y,t])
        return cases
    row=dict(id=key,request=request,paraphrase=paraphrase,source=source,actions=actions,
             family=family,cohort=cohort,provenance="independent-v21-steward",
             public=labels(public),probes=labels(probes),hidden=labels(hidden(key,public+probes)))
    if live:
        assert len(request)<135 and request.isascii()
        assert all(y is not None for _,_,y,_ in row['public'])
    return row


def panels():
    rows=[]
    for label,group in zip("ABCD",(familiar,composed,unfamiliar,new_families),strict=True):
        items=[record(label,g) for g in group()]
        assert len(items)==16
        rows.extend(items)
    rows.sort(key=lambda x:x['id'])
    guest=[record('guest',g) for g in live_tasks()]
    setups=[record('setup',g) for g in prerequisites()]
    assert len(guest)==8 and len(setups)==2
    for item,setup in zip(guest[6:],setups,strict=True):
        assert item['public']!=setup['public']
        item['setup']=setup
    all_tasks=rows+guest+setups
    for k in ('id','request','paraphrase','actions'):
        assert len({digest(t[k]) for t in all_tasks})==len(all_tasks),k
    return rows,guest,all_tasks


def verify(row,run,traced):
    original=row['actions']
    other=relabel(original,int(row['id'],16))
    assert 0<len(original)<=96
    programs=[lower(g) for g in (original,other)]
    peaks=[0,0]
    cases=row['public']+row['probes']+row['hidden']
    for xs,s,y,t in cases:
        answer=(6,0,s,xs) if y is None else (0,y,t,xs)
        for k,code in enumerate(programs):
            result=run(code,xs,s)
            if result[:4]!=answer or result!=traced(code,xs,s):
                raise ValueError((row['id'],k,(xs,s),result,answer))
            peaks[k]=max(peaks[k],result[4])
    if row['cohort'] in ('guest','setup'):
        assert max(peaks)<=4096
    return dict(id=row['id'],relabel=other,lowered=programs[0],steps=peaks,cases=len(cases),
                overflows=sum(y is None for _,_,y,_ in cases),
                flow=digest(topology(original)),dependency=digest(canonical(original)))


def seal(folder):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    rows,guest,all_tasks=panels()
    with tempfile.TemporaryDirectory() as work:
        vm,traced,_=engines(Path(work))
        proofs=[verify(t,vm,traced) for t in all_tasks]
    exclusions=[dict(id=t['id'],action_digest=digest(t['actions']),flow=p['flow'],
                     dependency=p['dependency'],family=t['family'],cohort=t['cohort'])
                for t,p in zip(all_tasks,proofs,strict=True)]
    public=[{k:t[k] for k in ('id','request','paraphrase','public','probes')} for t in rows]
    files=dict(public=public,private=rows,guest=guest,witnesses=proofs,exclusions=exclusions)
    manifest=dict(counts=Counter(t['cohort'] for t in all_tasks),sha256={},
                  total=len(all_tasks),cases=sum(p['cases'] for p in proofs),
                  overflows=sum(p['overflows'] for p in proofs),max_fuel=max(max(p['steps']) for p in proofs),
                  layouts=2)
    for name,data in files.items():
        path=folder/(name+'.json')
        with path.open('xb') as f:
            f.write(encoded(data))
        manifest['sha256'][path.name]=digest(data)
    with (folder/'manifest.json').open('xb') as f:
        f.write(encoded(manifest))
    print(encoded(manifest).decode())


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("enable assertions")
    seal(sys.argv[1])
