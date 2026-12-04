"""Offline caller training and validation; no formula table enters the guest."""
from .corpus import make_program

SPECS={
"linked-sum":("ACC X Y CALL0 +",["Accumulate the output of slot zero for each item.","Add the result of object 0 to the accumulator.","Sum object zero's outputs over the collection.","Run slot zero on x and y, then add its result to the running total."],["Sum everything returned by the first saved object.","Fold over the list by adding the answer from object zero."]),
"linked-scale":("ACC X Y CALL0 A * +",["For each item, multiply the output of object zero by {a} and add it to the accumulator.","Sum {a} times the results of slot 0 over the list.","Scale each saved-object output by {a} before totaling the collection.","Accumulate {a} times slot zero's result for each x."],["Use a gain of {a} on the output of slot zero before accumulating.","Take each result from the first object times {a} and add it to the total."]),
"linked-square":("ACC X Y CALL0 X Y CALL0 * +",["For each item, square the output of object zero and add it to the accumulator.","Sum the squares of all results from slot 0.","Run object zero on each item, then total its squared outputs.","Accumulate the square of slot zero's result for each x."],["Add every squared answer from the first object into the running total.","Square each value returned by slot zero and sum these values."]),
"linked-last":("LAST X Y CALL0 +",["Add the output of slot zero to the previous result.","Return the last answer plus object zero's new result.","Keep the previous answer and increase it by slot 0's output for x and y.","Call the first object and add what it returns to the retained value."],["Credit the answer already saved with the result from object zero.","Increase the previous answer by what the first saved object calculates."]),
"linked-offset":("X Y CALL0 A +",["Increase the output of object zero by {a}.","Return the first saved object's answer plus {a}.","Run slot 0 on both inputs and add {a} to its result.","Offset slot zero's output upward by {a}."],["Take the result from slot zero and increase it by {a}.","Add {a} to what object zero computes."]),
"linked-y":("X Y CALL0 Y +",["Add y to the output of slot zero.","Return object zero's result plus the second input.","Run the first object and increase the result by y.","Compute slot 0 on the inputs, then add the second argument."],["Give me the first saved result with y added.","The amount is the object-zero output plus y."]),
"linked-scale-single":("X Y CALL0 A *",["Multiply the output of object zero by {a}.","Scale slot 0's answer by {a}.","Return {a} times the first saved object's result.","Call slot zero and apply a gain of {a}."],["Stretch the result from object zero by {a}.","Use the saved computation as a factor multiplied by {a}."]),
"distractor-sum":("ACC X +",["Sum each x in the collection.","Accumulate the inputs directly.","Fold the list by adding x.","Build the running sum of all items."],["Give me the input total.","Add the next x to the accumulator."]),
"distractor-square":("ACC X X * +",["Sum the squares of x over the collection.","Accumulate x times x.","Square the input and add to the accumulator.","Fold over the input squares by addition."],["Total the squares of all input readings.","Accumulate the square of the current number."]),
"distractor-last":("LAST X +",["Add x to the previous result.","Increase the saved answer by x.","Maintain a running result by adding x.","Add the first input to the retained value."],["Credit the last answer with x.","Carry over the result and add the current input."]),
"distractor-decline":("",["I want a new calculation.","Fix my object.","Change that earlier formula somehow.","Do a useful transformation."],["Make the numbers better.","I need another kind of answer."])
}

def cases(split):
    rows=[]
    pure=[make_program("X Y +",0,0),make_program("X Y -",0,0),make_program("X A * B +",2,1)]
    for name,(expr,train,dev) in SPECS.items():
        phrases=train if split=="train" else dev
        for i,prompt in enumerate(phrases):
            for j,a in enumerate((2,4,7,9) if "{" in prompt and split=="train" else (11,)):
                rows.append(dict(id=f"link.{split}.{name}.{i}.{j}",group=name,prompt=prompt.format(a=a),rows=make_program(expr,a,0),
                            fold=name in ("linked-sum","linked-scale","linked-square","distractor-sum","distractor-square"),
                            prior_slot0=pure[(i+j)%3],ambiguous=not expr))
    return rows
