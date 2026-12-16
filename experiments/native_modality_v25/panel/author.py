"""Hand-authored synthetic scripts. Serializes the frozen fixtures, no inference."""
import json

CASES = []
X, Y, Z = 1001, 1002, 1003


def function(fid, *tape, event=0, period=1, highlight=None):
    rows = [[12, fid, int(3 in tape), 0]]
    for op in (*tape, 22):
        if isinstance(op, tuple):
            rows.append([13, fid, *op])
        elif op >= X:
            rows.append([13, fid, 1, op])
        else:
            rows.append([13, fid, op, 0])
    if event:
        rows.append([15, fid, event, period])
    if highlight is not None:
        rows.append([18, fid, 14, highlight])
    return rows


def add(sid, labels, setup, rows, selected, hidden, *dialog):
    cols = []
    for i, label in enumerate(labels.split()):
        typ = 3 if label == "Date" else 1
        cols.append([11, X+i, typ, *label.encode("ascii").ljust(16, b"\0")])
    group = dict(R="references", E="events", C="conditional", P="personal")[sid[0]]
    CASES.append(dict(id=sid, group=group, setup=cols+setup, rows=rows,
                      select=selected, hidden=hidden,
                      turns=[dict(request=r, clarify=c) for r, c in dialog]))


# Existing identities, partial edits and reference resolution.
add("R01", "Lent Returned", function(10, X, Y, 8)+function(67, 3, Y, 7),
    [[13, 2], [41, 5]], [10], [[9, 0], [1, 17], [0, 0], [-4, -2]],
    ("Can you make this one larger? Leave the other number alone.",
     "Enlarge only the selected result, the difference between Lent and Returned."))

add("R02", "East West Spare", function(10, 3, X, 7)+function(42, Z),
    [[11, 3, 5], [5, 17, 4]], [Y], [[8, 0, 1], [-9, -6, 8], [5, 17, 1], [1, 89, 8]],
    ("Switch my running total over to this column instead. Keep the spare reading.",
     "In the existing sum, replace East with the selected West field. Keep it manual."))

add("R03", "Altitude", function(10, X, (2, 81), 8, event=1),
    [[951], [129]], [10], [[293], [293], [0], [-17]],
    ("The offset should actually be 293. That's the only change.",
     "Subtract 293 instead of 81 from the latest Altitude and keep the automatic updates."))

add("R04", "Inbound Outbound", function(10, X, Y, 7)+function(93, 3, X, 7),
    [[23, 7], [8, 21]], [10], [[13, 8], [-9, 3], [0, -17], [31, 31]],
    ("I need the net here instead of adding those two numbers. Inbound less Outbound.",
     "Change only the selected latest-row addition to subtraction in the same order."))

add("R05", "Depth Wind", function(10, X, highlight=61)+function(51, Y, highlight=22),
    [[67, 34], [77, 3]], [10], [[106, 23], [107, 22], [108, 6], [-41, 27]],
    ("Raise this red alert limit to 107, leaving everything else as is.",
     "For the selected Depth output only, show red if strictly greater than 107."))

add("R06", "Kilns Fans", function(10, 3, X, 7),
    [[3, 6], [1, 11]], [Y], [[-1, 0], [7, 7], [0, -8], [-3, 2]],
    ("Do the same for this column too. I need both figures to stay on screen.",
     "Keep the Kilns total and add a separate sum across all entries of the selected Fans column."))

# Execution policy changes. Timers far beyond the disconnected probe interval.
add("E01", "Kilos", function(10, 3, X, 7),
    [[12], [13]], [], [[4], [4], [-7], [0]],
    ("Always do that when I add something.",
     "Subscribe the existing total to new rows. Don't change the calculation."))

add("E02", "Sent Received", function(10, X, Y, 8, event=1)+function(86, 3, Y, 7, event=1),
    [[13, 17], [40, 5]], [10], [[1, 10], [4, -3], [8, 8], [37, 1]],
    ("Stop updating this one automatically, but don't get rid of it.",
     "Make only my selected Sent minus Received number manual. Leave the other subscription alone."))

add("E03", "Rate", function(10, X, (2, 9), 9, event=2, period=300),
    [[3], [7]], [], [[11], [-8], [0], [7]],
    ("That's too frequent. Once every 947 seconds is plenty.",
     "Change the current refresh timer interval to 947 seconds, keeping the same formula."))

add("E04", "Before After", function(10, Y, X, 8, event=1),
    [[13, 28], [5, 83]], [10], [[17, 12], [0, 9], [1, 1], [-8, 71]],
    ("Instead of following each entry, check this every 673 seconds.",
     "Replace the row subscription with a 673 second repeating timer on this result."))

add("E05", "Width Height", function(10, X, Y, 9, event=2, period=900),
    [[15, 5], [3, 73]], [], [[6, 8], [-2, 6], [7, 0], [7, 86]],
    ("Waiting for a refresh is annoying. Do it as soon as I add a measurement instead.",
     "Switch the existing product from its timer to automatic execution on each appended row."))

add("E06", "Litres Trips", function(10, 3, X, 7, event=1)+function(34, 3, Y, 7),
    [[50, 2], [21, 1]], [34], [[-4, 8], [12, 0], [2, -1], [7, 1]],
    ("Keep this one current on new entries too. Don't disturb the first one.",
     "Enable on-append updates for the selected Trips total. Litres should still update automatically."))

# Composition. The frozen virtual calendar is December 2026.
add("C01", "Date Change", [],
    [["2026-11-30", 901], ["2026-12-01", 63], ["2026-12-09", -17], ["2025-12-10", 2]],
    [], [["2026-12-31", 59], ["2027-01-01", -2], ["2026-12-01", -31], ["2026-11-30", 7]],
    ("What do the changes for this month add up to? Include the reversals.",
     "Sum Change only for rows whose Date matches the current calendar year and month."))

add("C02", "Minutes", [], [[44], [43], [51], [-4]], [], [[43], [44], [44], [0]],
    ("How many of these sessions ran longer than 43 minutes?",
     "Count rows where Minutes is strictly greater than 43, not the sum of those minutes."))

add("C03", "Score Award", [], [[9, 4], [16, 185], [6, 12]], [],
    [[11, 51], [10, -5], [99, 34], [1, 0]],
    ("For scores below 11, what's the combined award?",
     "Add up Award across all rows where Score is strictly less than 11."))

add("C04", "Sheets Copies", [], [[5, 3], [8, 2], [3, 7]], [],
    [[3, 7], [0, 19], [-3, 8], [11, 9]],
    ("How many sheets did we print in all? Each job's sheets are per copy.",
     "Total the products of Sheets and Copies across every row."))

add("C05", "Hours Rate", [], [[7, 6], [-1, 15], [2, 31]], [],
    [[0, 13], [11, -7], [-3, 8], [4, 17]],
    ("I want total pay across shifts. Disregard shifts with negative hours.",
     "Sum Hours times Rate for rows with Hours above zero. Other rows contribute zero."))

add("C06", "Issued Used", function(10, 3, X, 7)+function(32, 3, Y, 7),
    [[19, 3], [13, 6]], [], [[5, 8], [-2, 0], [8, 8], [37, 41]],
    ("Keep both totals visible and give me what's left overall as a third number.",
     "Add one more result, total Issued minus total Used. Preserve the two totals I have."))

# Personal objectives with follow-ups, no invented private requests.
add("P01", "Blanks", [], [[7], [5], [19]], [], [[17], [9], [-4], [0]],
    ("I am preparing a workshop. How many blanks have arrived altogether?",
     "Give me a total of Blanks across all deliveries."),
    ("Keep that in sync as more deliveries arrive.",
     "Make the total update automatically every time I add a row."))

add("P02", "Target Done", [], [[11, 5], [27, 16]], [], [[6, 6], [3, 10], [0, -6], [31, 4]],
    ("How far short of my practice target was I last time? Show a negative gap if I went over.",
     "For the latest session, report Target minus Done."),
    ("Can you put that on the right?",
     "Move the existing gap result to the right-hand position. Keep the formula."))

add("P03", "Crates", [], [[17], [4], [2]], [], [[5], [1], [-9], [0]],
    ("I'm doing a stocktake. What's the number of crates across all the sheds?",
     "Sum the Crates column across all rows."),
    ("Warn me in red when that exceeds 28.",
     "Set a red highlight on the total whenever it is strictly greater than 28."))

add("P04", "Length Breadth", [], [[3, 5], [13, 7]], [], [[0, 7], [4, 17], [8, 8], [-7, 6]],
    ("I need the floor area for the room I just measured.",
     "Show Length multiplied by Breadth for the latest row."),
    ("Make that easier to read from across the room. Just enlarge it.",
     "Use the large display size for my existing area."))

add("P05", "Earned Redeemed", [], [[12, 4], [32, 7]], [], [[27, 5], [-8, 11], [3, 0], [1, 49]],
    ("How many points did I earn in total before redemptions?",
     "Add Earned across all visits."),
    ("Actually I'd prefer that number to tell me what's left after all redemptions.",
     "Replace the total with the sum of Earned minus Redeemed across all rows."))

add("P06", "Measured", [], [[4], [11], [29]], [], [[114], [7], [0], [-4]],
    ("Correct the newest sensor reading by adding a bias of 37.",
     "Show the latest Measured plus 37."),
    ("Calibration came back. It's 53 instead. Keep the rest.",
     "In my existing result change the added constant from 37 to 53."))

if __name__ == "__main__":
    print("[\n" + ",\n".join(json.dumps(case, ensure_ascii=True) for case in CASES) + "\n]")

