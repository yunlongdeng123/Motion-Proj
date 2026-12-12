"""Inline SVG comparison chart without external dependencies."""
def grouped(pairs):
    h=218; w=820; y0=169; scale=144/max(max(v) for v in pairs.values())
    s=[f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="各时段一秒配对规划差"><g font-size="13" fill="#bcd0dc">']
    for j,level in enumerate([0,.2,.4,.6,.8]):
        y=y0-scale*level
        if y<0:continue
        s.append(f'<text x="3" y="{y+5}">{level:.1f}</text><path d="M29 {y}H813" stroke="#334450"/>')
    for idx,(k,v) in enumerate(pairs.items()):
        x=45+idx*78
        for j,(n,c) in enumerate(zip(v,['#8d9caf','#65dcbd','#f3c56a'])):
            s.append(f'<rect x="{x+j*17}" y="{y0-scale*n}" width="14" height="{scale*n}" rx="2" fill="{c}"><title>{k} · {n:.3f} m</title></rect>')
        s.append(f'<text x="{x+23}" y="190" text-anchor="middle">{k}</text>')
    s.append('</g></svg>')
    return ''.join(s)
def architecture():
    boxes=['原机位三目前视','同位姿 · 同历史','冻结 UniAD','配对规划差','闭环传感器','策略执行记录','DriveArena','驾驶评分']
    return '<figure aria-label="架构组件图">'+''.join(f'<span>{b}</span>' for b in boxes)+'</figure>'
