"""Small capability-granted byte volumes, stored transactionally with application frames."""
from contextlib import closing
import hashlib
import hmac
import secrets
import struct

TOKEN=struct.Struct("<Q16s")
MAX_SIZE=4096
MAX_VOLUMES=32


def initialize(kernel):
    with closing(kernel.connect()) as db,db:
        db.execute("""CREATE TABLE IF NOT EXISTS wb_volumes (
            id INTEGER PRIMARY KEY, digest BLOB NOT NULL, version INTEGER NOT NULL, data BLOB NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS wb_mounts (
            app INTEGER PRIMARY KEY, volume INTEGER NOT NULL, offset INTEGER NOT NULL)""")


def create(kernel,size):
    with closing(kernel.connect()) as db,db:
        db.execute("BEGIN IMMEDIATE")
        return allocate(db,size)


def allocate(db,size):
    """Allocate within the caller's transaction so a device can publish its initial image atomically."""
    if type(size) is not int or not 1<=size<=MAX_SIZE:raise ValueError("volume size must be 1..4096 bytes")
    if db.execute("SELECT COUNT(*) FROM wb_volumes").fetchone()[0]>=MAX_VOLUMES:
        raise ValueError("volume quota reached")
    cap=secrets.token_bytes(16)
    key=db.execute("INSERT INTO wb_volumes (digest,version,data) VALUES (?,1,?)",
                   (hashlib.sha256(cap).digest(),bytes(size))).lastrowid
    return TOKEN.pack(key,cap)


def authorized(db,ticket,volume):
    if not isinstance(ticket,bytes) or len(ticket)!=TOKEN.size:raise ValueError("invalid capability")
    uid,key=TOKEN.unpack(ticket)
    if uid>=2**63:raise ValueError("invalid capability")
    table="wb_volumes" if volume else "apps"
    row=db.execute(f"SELECT * FROM {table} WHERE id=?",(uid,)).fetchone()
    if row is None or not hmac.compare_digest(row["digest"],hashlib.sha256(key).digest()):
        raise ValueError("volume or application capability denied")
    return row


def read(kernel,ticket):
    with closing(kernel.connect()) as db:
        item=authorized(db,ticket,True)
        return item["version"],bytes(item["data"])


def mount(kernel,app_ticket,expected_version,volume_ticket,offset):
    """Only the holder of both capabilities may map one volume into a guest."""
    if type(offset) is not int or offset<16:raise ValueError("volume overlaps the input header")
    with closing(kernel.connect()) as db,db:
        db.execute("BEGIN IMMEDIATE")
        app=authorized(db,app_ticket,False)
        disk=authorized(db,volume_ticket,True)
        if app["version"]!=expected_version:raise ValueError("stale application revision")
        end=offset+len(disk["data"])
        if end>len(app["state"]):raise ValueError("volume exceeds guest arena")
        if db.execute("SELECT 1 FROM wb_mounts WHERE app=?",(app["id"],)).fetchone():
            raise ValueError("this application already has a mounted volume")
        db.execute("INSERT INTO wb_mounts VALUES (?,?,?)",(app["id"],disk["id"],offset))
        loaded=app["state"][:offset]+disk["data"]+app["state"][end:]
        db.execute("UPDATE apps SET state=?,version=version+1 WHERE id=?",(loaded,app["id"]))
        # An application rollback predating a newly authorized mapping must not
        # restore a pre-mount arena snapshot over the mapping.
        db.execute("DELETE FROM undo WHERE id=?",(app["id"],))
        return dict(offset=offset,bytes=len(disk["data"]),volume=disk["id"],
                    volume_revision=disk["version"],version=expected_version+1)


def mounted(db,app_id):
    return db.execute("""SELECT v.id,v.data,m.offset FROM wb_mounts m JOIN wb_volumes v ON m.volume=v.id
                         WHERE m.app=?""",(app_id,)).fetchone()


def refresh(state,disk):
    if disk is not None:
        off=disk["offset"]
        state[off:off+len(disk["data"])]=disk["data"]


def commit_frame(db,app_id,disk):
    if disk is not None:
        data=db.execute("SELECT substr(state,?,?) FROM apps WHERE id=?",
                        (disk["offset"]+1,len(disk["data"]),app_id)).fetchone()[0]
        if data!=disk["data"]:
            db.execute("UPDATE wb_volumes SET data=?,version=version+1 WHERE id=?",(data,disk["id"]))
