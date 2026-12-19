import argparse,json
from .prepare import prepare
from .bridge import build_bank,write_bank


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--config',required=True);a.add_argument('--output',required=True)
    a=sub.add_parser('solve');a.add_argument('--input',required=True);a.add_argument('--output',required=True)
    a.add_argument('--backend',choices=['torch'],default='torch');a.add_argument('--device',default='cuda:0');a.add_argument('--iterations',type=int,default=800)
    a=sub.add_parser('bank');a.add_argument('--joint-run',required=True);a.add_argument('--retarget',required=True);a.add_argument('--object',required=True);a.add_argument('--output',required=True)
    a.add_argument('--style-weight',type=float,default=.1);a.add_argument('--relation-weight',type=float,default=.05)
    args=p.parse_args()
    if args.command=='prepare':
        r=prepare(args.config,args.output);summary=dict(frames=len(r['selected_frames']),observations=len(r['observations']),contacts=len(r['contacts']),pending_relations=r['pending_relations'])
    elif args.command=='solve':
        from .torch_solver import solve_tensor
        r=solve_tensor(args.input,args.output,args.device,args.iterations)
        summary={k:r[k] for k in ('solver_success','nfev','wall_seconds','initial_cost','final_cost','camera_scale','object_scale','optimizer_input_ready')}
    else:summary=write_bank(build_bank(args.joint_run,args.retarget,args.object,args.style_weight,args.relation_weight),args.output)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
