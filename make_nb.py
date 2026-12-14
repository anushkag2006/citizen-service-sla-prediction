import nbformat, re
src=open('build/nb_source.py').read()
cells=[]
for blk in re.split(r'^# %%', src, flags=re.M)[1:]:
    if blk.startswith(' [markdown]'):
        body=blk[len(' [markdown]'):].strip('\n')
        body='\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.split('\n'))
        cells.append(nbformat.v4.new_markdown_cell(body))
    else:
        cells.append(nbformat.v4.new_code_cell(blk.strip('\n')))
nb=nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
nbformat.write(nb,'Citizen_Service_SLA_Model.ipynb')
print(len(cells))
