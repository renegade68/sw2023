/* sw2023ref 0.3.1: fixed-H and separate LOO independent SW2023 reference core.
   No ridge, fallback, or inference. Numerical rank threshold is our choice. */
mata:
void swrf_fail(string scalar reason)
{
    st_local("swrf_reason",reason)
    _error(3498)
}
real matrix swrf_rotation(real colvector d)
{
    real matrix V
    real colvector v
    real scalar m,k,j,pass,L
    m=rows(d); V=J(m,m,0); k=0
    for(j=1;j<=m;j++) {
        v=J(m,1,0); v[j]=1
        for(pass=1;pass<=2;pass++) {
            v=v-d*quadcross(d,v)
            if(k>0) v=v-V[.,1..k]*(V[.,1..k]'*v)
        }
        L=sqrt(quadsum(v:^2))
        if(L>1e-10) {
            k++; V[.,k]=v/L
        }
        if(k==m-1) break
    }
    if(k!=m-1) swrf_fail("Could not construct an orthogonal basis.")
    V[.,m]=d
    return(V')
}
struct swrf_local_result {
    real colvector pred
    real rowvector diagnostics
}
struct swrf_result {
    real matrix values, diagnostics
}
struct swrf_local_result scalar swrf_local(real matrix Z, real colvector Y, real rowvector h)
{
    struct swrf_local_result scalar o
    real matrix dz,A
    real colvector w,sv,b
    real scalar i,n,s,neff,ratio
    n=rows(Z);s=cols(Z)
    o.pred=J(n,1,.);o.diagnostics=J(1,2,.)
    for(i=1;i<=n;i++) {
        st_local("swrf_row",strofreal(i))
        dz=(Z:-Z[i,.]):/h
        if(sum(rowmissing(dz))) swrf_fail("Nonfinite scaled coordinate differences.")
        w=exp(-.5:*rowsum(dz:^2))
        A=(J(n,1,1),dz):*sqrt(w)
        if(sum(rowmissing(A))) swrf_fail("Nonfinite weighted design.")
        sv=svdsv(A);ratio=min(sv)/max(sv)
        neff=sum(w)^2/sum(w:^2)
        if(ratio>=. | ratio<1e-10) swrf_fail("Local design is rank deficient or ill-conditioned (singular-value ratio < 1e-10).")
        b=qrsolve(A,Y:*sqrt(w))
        if(sum(rowmissing(b))) swrf_fail("Nonfinite local-linear coefficient.")
        o.pred[i]=b[1]
        o.diagnostics=(min((o.diagnostics[1],neff)),min((o.diagnostics[2],ratio)))
    }
    return(o)
}
real matrix swrf_recover(real colvector r1,real colvector r2,real colvector r3,
    real scalar dn,string scalar method)
{
    real colvector se,mu,v,a2
    real scalar i,c3
    c3=sqrt(2/pi())*(4-pi())/pi()
    se=J(rows(r1),1,0);a2=J(rows(r1),1,(pi()-2)/pi())
    for(i=1;i<=rows(r1);i++) {
        if(r3[i]<=0) se[i]=(-r3[i]/c3)^(1/3)
        else if(method=="hms") {
            se[i]=(r3[i]/.016741474)^(1/3)
            a2[i]=.14471441
        }
    }
    mu=sqrt(2/pi()):*se
    v=rowmax((r2-a2:*se:^2,J(rows(r1),1,0)))
    return((r1,r2,r3,se,mu,sqrt(v),r1+dn:*mu,r3:>0,v:==0))
}
struct swrf_result scalar swrf_fit(real matrix Z,real colvector U,
    real matrix H,real scalar dn,string scalar method)
{
    struct swrf_result scalar o
    struct swrf_local_result scalar l1,l2,l3
    real colvector e
    st_local("swrf_stage","input")
    st_local("swrf_row","0")
    if(cols(Z)<1 | cols(Z)>5 | rows(Z)<cols(Z)+2 | rows(U)!=rows(Z) |
       cols(H)!=cols(Z) | rows(H)!=3 | dn<=0 | dn>=. |
       (method!="svkz" & method!="hms")) swrf_fail("Invalid fixed-H core input.")
    if(sum(rowmissing((Z,U))) | sum(rowmissing(H)) | min(H)<=0) swrf_fail("Missing input or invalid bandwidth.")
    st_local("swrf_stage","r1")
    l1=swrf_local(Z,U,H[1,.]);e=(U-l1.pred):/dn
    if(sum(rowmissing((e,e:^2,e:^3)))) swrf_fail("Nonfinite scaled residual moments.")
    st_local("swrf_stage","r2")
    l2=swrf_local(Z,e:^2,H[2,.])
    st_local("swrf_stage","r3")
    l3=swrf_local(Z,e:^3,H[3,.])
    st_local("swrf_stage","recovery")
    o.values=swrf_recover(l1.pred,l2.pred,l3.pred,dn,method)
    if(sum(rowmissing(o.values))) swrf_fail("Nonfinite moment recovery.")
    o.diagnostics=l1.diagnostics\l2.diagnostics\l3.diagnostics
    return(o)
}
struct swrf_candidate {
    real colvector full, loo
    real scalar ok, score
    real rowvector diag
}
struct swrf_selection {
    real colvector pred
    real rowvector h, selected
    real matrix table
}
struct swrf_auto_result {
    real matrix H, selection, cv1, cv2, cv3
    real rowvector h0
}
real scalar swrf_grid_ok(real colvector grid)
{
    if(rows(grid)<1 | rows(grid)>101 | min(grid)<=0 | sum(rowmissing(grid))) return(0)
    if(rows(grid)>1) {
        if(min(grid[2..rows(grid)]-grid[1..(rows(grid)-1)])<=0) return(0)
    }
    return(1)
}
real rowvector swrf_base(real matrix Z)
{
    real rowvector h
    h=sqrt(diagonal(variance(Z)))':*rows(Z)^(-1/(cols(Z)+4))
    if(min(h)<=0 | sum(rowmissing(h))) swrf_fail("Zero or nonfinite coordinate scale in base bandwidth.")
    return(h)
}
struct swrf_candidate scalar swrf_candidate_fit(real matrix Z,real colvector Y,real rowvector h)
{
    struct swrf_candidate scalar o
    real matrix dz,A
    real colvector ids,w,lw,sv,b,yy
    real scalar i,mode,n,ratio,neff
    n=rows(Z);o.full=J(n,1,.);o.loo=J(n,1,.)
    o.ok=0;o.score=.;o.diag=J(1,4,.)
    if(min(h)<=0 | sum(rowmissing(h))) return(o)
    for(mode=0;mode<=1;mode++) {
        for(i=1;i<=n;i++) {
            ids=1::n
            if(mode) ids=select(ids,ids:!=i)
            dz=(Z[ids,.]:-Z[i,.]):/h;yy=Y[ids]
            if(sum(rowmissing(dz))) return(o)
            lw=-.5:*rowsum(dz:^2)
            if(sum(rowmissing(lw))) return(o)
            w=exp(lw:-max(lw))
            A=(J(rows(ids),1,1),dz):*sqrt(w)
            if(sum(rowmissing(A))) return(o)
            sv=svdsv(A);ratio=min(sv)/max(sv)
            neff=sum(w)^2/sum(w:^2)
            o.diag[mode+1]=min((o.diag[mode+1],ratio))
            o.diag[mode+3]=min((o.diag[mode+3],neff))
            if(ratio>=. | ratio<1e-10) return(o)
            b=qrsolve(A,yy:*sqrt(w))
            if(sum(rowmissing(b))) return(o)
            if(mode) o.loo[i]=b[1]
            else o.full[i]=b[1]
        }
    }
    o.score=mean((Y-o.loo):^2)
    if(o.score>=.) return(o)
    o.ok=1
    return(o)
}
struct swrf_selection scalar swrf_select(real matrix Z,real colvector Y,
    real rowvector h0,real colvector grid)
{
    struct swrf_selection scalar o
    struct swrf_candidate scalar c
    real scalar k,best,valid
    best=0;valid=0;o.table=J(rows(grid),7,.)
    for(k=1;k<=rows(grid);k++) {
        c=swrf_candidate_fit(Z,Y,grid[k]:*h0)
        o.table[k,.]=(grid[k],c.score,c.ok,c.diag)
        if(!c.ok) continue
        valid++
        if(best==0) {
            best=k;o.pred=c.full
        }
        else if(c.score<o.table[best,2]) {
            best=k;o.pred=c.full
        }
    }
    if(best==0) swrf_fail("No supported full/LOO bandwidth candidate; adjust declared grid or data geometry.")
    o.h=grid[best]:*h0
    o.selected=(best,grid[best],best==1,best==rows(grid),valid)
    return(o)
}
struct swrf_auto_result scalar swrf_autofit(real matrix Z,real colvector U,
    real scalar dn,string scalar method,real colvector grid)
{
    struct swrf_auto_result scalar o
    struct swrf_selection scalar a,b,c
    real colvector e
    st_local("swrf_stage","bandwidth_input");st_local("swrf_row","0")
    if(cols(Z)<1 | cols(Z)>5 | rows(Z)<cols(Z)+2 | rows(U)!=rows(Z) |
       dn<=0 | dn>=. | (method!="svkz" & method!="hms") |
       sum(rowmissing((Z,U)))) swrf_fail("Invalid automatic-bandwidth input.")
    if(rows(grid)<1 | rows(grid)>101 | min(grid)<=0 | sum(rowmissing(grid))) swrf_fail("Invalid multiplier grid.")
    if(rows(grid)>1) {
        if(min(grid[2..rows(grid)]-grid[1..(rows(grid)-1)])<=0) swrf_fail("Multipliers must be strictly increasing.")
    }
    o.h0=swrf_base(Z)
    st_local("swrf_stage","r1_selection")
    a=swrf_select(Z,U,o.h0,grid)
    e=(U-a.pred):/dn
    if(sum(rowmissing((e,e:^2,e:^3)))) swrf_fail("Nonfinite scaled residual moments.")
    st_local("swrf_stage","r2_selection")
    b=swrf_select(Z,e:^2,o.h0,grid)
    st_local("swrf_stage","r3_selection")
    c=swrf_select(Z,e:^3,o.h0,grid)
    o.H=a.h\b.h\c.h;o.selection=a.selected\b.selected\c.selected
    o.cv1=a.table;o.cv2=b.table;o.cv3=c.table
    return(o)
}
// Defined last: identify a completely loaded matching reference core.
string scalar swrf_api_version()
{
    return("0.3.1")
}
end
