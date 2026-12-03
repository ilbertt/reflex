import unittest
from .objects import extract,apply

class ObjectTests(unittest.TestCase):
    def test_exact(self):
        for text,kind,value in (("five seconds",2,5000),("0.023 seconds",2,23),
                                ("-13 ms",2,-13),("0.5 ms",8,500),("2 minutes",2,120000),
                                ("one thousand two hundred and five milliseconds",2,1205),
                                ("negative eleven",1,-11),("minus six",1,-6),
                                ("-2147483648",1,-2147483648),("2147483647",1,2147483647),
                                ("5 MiB",7,5),("worker failure",4,4),("batch floor",5,1)):
            with self.subTest(text=text):
                self.assertTrue(any(r[:2]==[kind,value] and r[2]>=0 for r in extract(text)))
        with self.assertRaises(ValueError):extract("2147483648")
        with self.assertRaises(ValueError):extract("1 "*60)
        a=extract("9 ms and 9 ms")
        self.assertEqual([(i,j) for k,v,i,j in a if k==2 and v==9],[(0,4),(9,13)])
    def test_atomic(self):
        old=[1,20,80,10,4]
        bank=extract("batch floor, -11, 0.1 ms, policy 9, 60001 ms")
        def obj(k,v):return next(i for i,r in enumerate(bank) if r[:2]==[k,v])
        def check(rows,rev=1,mask=31):
            return apply(old,mask,1,bank,rows,expected_revision=rev)
        self.assertEqual(check([[1,2,obj(5,1)]]),(0,[1,20,20,10,4],31,2))
        self.assertEqual(check([[2,3,obj(1,-11)]]),(0,[1,20,80,-1,4],31,2))
        for rows,rev,mask in (([[1,2,obj(5,1)]],0,31),([[1,2,obj(5,1)]],1,0),
                              ([[1,2,obj(6,9)]],1,31),([[1,2,obj(8,100)]],1,31),
                              ([[1,3,obj(1,-11)],[1,2,obj(2,60001)]],1,31)):
            status,state,a,r=check(rows,rev,mask)
            self.assertNotEqual(status,0);self.assertEqual((state,a,r),(old,mask,1))
