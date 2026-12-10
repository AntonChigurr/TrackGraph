"""Standard-library adapter for the unmodified Linux FASTrack submission ABI."""
from array import array
import argparse
import csv
import ctypes as c
import json
from pathlib import Path
from time import perf_counter


def read(path,dtypes):
    columns={key:array(kind) for key,kind in dtypes.items()}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            for key,col in columns.items():
                col.append(float(row[key]) if col.typecode=="f" else int(row[key]))
    return columns


def pointer(values):
    return c.c_void_p(values.buffer_info()[0])


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("submission",type=Path)
    cli.add_argument("event",type=Path)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    start=perf_counter()
    hit=read(Path(str(args.event)+"-hits.csv"),{"hit_id":"i","x":"f","y":"f","z":"f",
                                             "volume_id":"i","layer_id":"i","module_id":"i"})
    cells=read(Path(str(args.event)+"-cells.csv"),{"hit_id":"i","ch0":"i","ch1":"i","value":"f"})
    lib=c.CDLL(str((args.submission/"libModel.so").resolve()))
    lib.createModel.restype=c.c_void_p
    lib.createModel.argtypes=[c.c_char_p,c.c_int,c.c_char_p,c.c_int]
    lib.importHits.argtypes=[c.c_void_p,c.c_int]+[c.c_void_p]*7
    lib.importCells.argtypes=[c.c_void_p,c.c_int]+[c.c_void_p]*4
    lib.findTracks.argtypes=[c.c_void_p,c.c_void_p]
    lib.deleteModel.argtypes=[c.c_void_p]
    geometry=str((args.submission/"geometry.bin").resolve()).encode()
    links=str((args.submission/"connections.bin").resolve()).encode()
    model=lib.createModel(geometry,len(geometry),links,len(links))
    if not model:
        raise RuntimeError("FASTRack createModel returned a null pointer")
    labels=array("i",[0])*len(hit["hit_id"])
    try:
        lib.importHits(model,len(labels),*(pointer(x) for x in hit.values()))
        lib.importCells(model,len(cells["hit_id"]),*(pointer(x) for x in cells.values()))
        before=perf_counter()
        lib.findTracks(model,pointer(labels))
        elapsed=perf_counter()-before
    finally:
        lib.deleteModel(model)
    with args.output.open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("hit_id","track_id"))
        writer.writerows(zip(hit["hit_id"],labels,strict=True))
    print(json.dumps({"hits":len(labels),"cells":len(cells["hit_id"]),
                      "inference_s":elapsed,"wall_s":perf_counter()-start}))


if __name__=="__main__":
    main()
