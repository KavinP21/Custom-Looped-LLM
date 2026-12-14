"""Interactive chat for the new checkpoint format, with explicit context presets."""
import argparse
from .inference import Generator

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--tokenizer',default='assets/tokenizer');p.add_argument('--context',type=int,default=2048)
    p.add_argument('--depth',type=int,default=16);p.add_argument('--max-new-tokens',type=int,default=256)
    p.add_argument('--temperature',type=float,default=.7);a=p.parse_args()
    model=Generator(a.checkpoint,a.tokenizer,a.device,context=a.context)
    messages=[]
    print('Type /reset to clear the conversation or /quit to exit.')
    while True:
        try:prompt=input('You: ')
        except EOFError:break
        if prompt=='/quit':break
        if prompt=='/reset':messages=[];continue
        candidate=messages+[{'role':'user','content':prompt}]
        try:result=model.generate(candidate,depth=a.depth,max_new_tokens=a.max_new_tokens,temperature=a.temperature)
        except ValueError as exc:print(exc);continue
        print('Assistant:',result['text'])
        messages=candidate+[{'role':'assistant','content':result['text']}]

if __name__=='__main__':main()
