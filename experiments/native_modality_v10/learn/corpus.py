"""Offline-only learning examples. No phrase or expression table is linked into the guest."""
import json
from pathlib import Path
import random

X,Y,ACC,LAST,IMM,ADD,SUB,MUL,LT,EQ,SELECT,CALL=range(1,13)
# Numerical postfix teachers. Parameter placeholders are replaced only in the offline compiler.
# CALL0 takes two stack operands and returns the previous slot-0 computation on those values.
SPEC={
"plus":("X Y +",["Add x and y.","Compute the sum of both inputs.","Make a calculator for x plus y.","Combine the two numbers by addition."],["I want their total.","Return x increased by y."]),
"minus":("X Y -",["Subtract y from x.","Compute x minus y.","Make a calculator for the first input less the second.","Take the difference x - y."],["How much remains after removing y from x?","Deduct the second number from the first."]),
"reverse":("Y X -",["Subtract x from y.","Compute y minus x.","Take the second input less the first.","Return the difference y - x."],["Deduct the first number from the second.","What remains of y after taking x away?"]),
"product":("X Y *",["Multiply x by y.","Compute the product of both inputs.","Build a multiplier for x and y.","Return x times y."],["What does x multiplied by y give?","I need the two inputs multiplied."]),
"square":("X X *",["Square x.","Return x times itself.","Multiply the first input by itself.","Calculate x squared."],["Find the square of the first number.","Use x as both factors."]),
"shift":("X A +",["Add {a} to x.","Increase x by {a}.","Return x plus {a}.","Offset the first value upwards by {a}."],["Give me x shifted by {a}.","I need {a} added to the first number."]),
"cut":("X A -",["Subtract {a} from x.","Reduce x by {a}.","Return x minus {a}.","Deduct {a} from the first input."],["Take {a} off x.","Give me x with {a} removed."]),
"scale":("X A *",["Multiply x by {a}.","Scale the first input by {a}.","Return {a} times x.","Make a calculator for x times {a}."],["Stretch x by a factor of {a}.","I need {a} copies of x added together."]),
"affine":("X A * B +",["Multiply x by {a}, then add {b}.","Return {a} times x plus {b}.","Scale x by {a} and offset it by {b}.","Compute x * {a} + {b}."],["First use a gain of {a} on x, then add {b}.","Make the slope {a} and the intercept {b} for x."]),
"pre_scale":("X A + B *",["Add {a} to x, then multiply by {b}.","Return (x + {a}) times {b}.","Increase x by {a} before scaling by {b}.","Shift the input by {a}, and scale the result by {b}."],["Start with x increased by {a} and apply a gain of {b}.","Compute {b} times the sum of x and {a}."]),
"max":("X Y < Y X ?",["Return the larger of x and y.","Take the maximum of the two inputs.","Choose y when x is smaller; otherwise choose x.","Build max(x,y)."],["I only want the greater number.","Use whichever input comes out on top."]),
"min":("X Y < X Y ?",["Return the smaller of x and y.","Take the minimum of the two inputs.","Choose x when x is smaller; otherwise choose y.","Build min(x,y)."],["I only want the lesser number.","Give me whichever number is lower."]),
"abs_x":("X 0 < 0 X - X ?",["Return the absolute value of x.","Make x nonnegative by negating it if negative.","Compute abs(x).","Use the magnitude of the first input."],["Drop the sign on x.","How far is x from zero?"]),
"last_plus":("LAST X +",["Add x to the previous result.","Return the last answer plus x.","Keep a running total by adding x to my last result.","Increment the retained value by x."],["Roll the new input into the previous answer by addition.","Increase the saved answer by the first value."]),
"last_minus":("LAST X -",["Subtract x from the previous result.","Return the last answer minus x.","Decrease the retained result by x.","Deduct x from my previous answer."],["Take the next x out of the running result.","Reduce the saved answer by the first value."]),
"last_scale":("LAST X *",["Multiply the previous result by x.","Return x times the last answer.","Scale the retained result by x.","Keep a running product with the previous answer and x."],["Use x as a factor on the saved answer.","Multiply the last result by the first number."]),
"fold_sum":("ACC X +",["Sum the values in the collection.","Add each x to the accumulator.","Accumulate a total over all input items.","Fold the list by adding the current item."],["Total the numbers in this list.","Keep a sum as the collection is traversed."]),
"fold_sq":("ACC X X * +",["Sum the squares of all values.","Square each item and add it to the accumulator.","Accumulate x times x over the collection.","Fold the list into a sum of squares."],["Give me the total after squaring each number.","Add the square of every item into the running total."]),
"fold_gate":("A X < ACC X + ACC ?",["Sum only items greater than {a}.","If x exceeds {a}, add it to the accumulator; otherwise keep the accumulator.","Accumulate the input values above {a}.","Fold the list by adding x only when {a} is less than x."],["Skip anything at or below {a} and total the rest.","A value contributes to the sum only above {a}."]),
"fold_lt":("X A < ACC X + ACC ?",["Sum only items less than {a}.","If x is below {a}, add it to the accumulator; otherwise keep the accumulator.","Accumulate the input values under {a}.","Fold the list by adding x only when x is less than {a}."],["Total only the numbers below {a}.","An item at or above {a} contributes nothing to the sum."]),
"gate_scale":("A X < X B * X ?",["If x exceeds {a}, multiply it by {b}; otherwise return x.","Scale x by {b} only for inputs above {a}.","Return x * {b} when {a} < x, else x.","For values greater than {a}, use a factor of {b}; keep the rest."],["Apply the gain {b} above the cutoff {a}. Leave other inputs alone.","Anything larger than {a} gets multiplied by {b}. Keep smaller inputs."]),
"equal":("X Y = A B ?",["Return {a} when x equals y, otherwise {b}.","If the inputs match choose {a}; if not choose {b}.","Use {a} for equal inputs and {b} for unequal ones.","When x and y are identical output {a}, else output {b}."],["Matching numbers should produce {a}; different numbers should produce {b}.","Give {b} on mismatch and {a} on a match."]),
"call_add":("X Y CALL0 A +",["Run object zero on x and y, then add {a}.","Add {a} to object 0's output for these inputs.","Invoke the first saved object and increase its answer by {a}.","Call slot 0 with x and y and shift its result by {a}."],["Use the answer from object zero with {a} added.","Pass both inputs through the first object; then add {a}."]),
"decline":("",["Make it nicer.","Change the formula somehow.","Do something with the numbers.","Fix the broken calculation."],["Please improve that.","Can you transform it appropriately?"]),
}
OPS={"X":X,"Y":Y,"ACC":ACC,"LAST":LAST,"+":ADD,"-":SUB,"*":MUL,"<":LT,"=":EQ,"?":SELECT,"CALL0":CALL}


def objects(text):
    from experiments.native_modality_v9.abi.objects import extract
    return extract(text)


def make_program(expr,a,b):
    rows=[]; stack=[]
    for token in expr.split():
        op=OPS.get(token,IMM)
        if op==IMM: args=[{"A":a,"B":b,"0":0}[token],0,0]
        elif op>=ADD:
            arity=3 if op==SELECT else 2
            inputs=stack[-arity:];del stack[-arity:]
            args=([0,*inputs] if op==CALL else inputs+[0]*(3-arity))
        else:args=[0,0,0]
        stack.append(len(rows));rows.append([op,*args])
    return rows


def cases(split):
    result=[]
    rng=random.Random(310 if split=="train" else 411)
    nums=[-4,-2,2,3,4,5,7,9,11] if split=="train" else [-7,-3,6,8,12,13]
    for name,(expr,train,dev) in SPEC.items():
        phrases=train if split=="train" else dev
        for j,wording in enumerate(phrases):
            for q in range(3 if "{" in wording and split=="train" else 1):
                a,b=rng.sample(nums,2)
                text=wording.format(a=a,b=b)
                result.append(dict(id=f"{split}.{name}.{j}.{q}",group=name,prompt=text,
                                   rows=make_program(expr,a,b),fold=name.startswith("fold_"),
                                   prior_slot0=[[X,0,0,0],[Y,0,0,0],[ADD,0,1,0]] if name=="call_add" else None,
                                   ambiguous=name=="decline"))
    return result
