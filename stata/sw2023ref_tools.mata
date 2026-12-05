/* Analysis companions 0.1.0. Point core sw2023ref 0.3.1 is unchanged.
   Local polynomial slopes are estimators of derivatives, not numerical
   derivatives of the moving smoother. See CI_SPEC.md for inference choices. */
mata:
struct swrt_data {
    real matrix Z, H, R
    real colvector U
    real scalar L, p
}
struct swrt_local_result {
    real matrix coef, diag
    real scalar ok, badrow
}
struct swrt_moment_result {
    real matrix moments, slopes, diag
    real scalar ok, badstage, badrow
}
struct swrt_eval_result {
    real matrix table, diag
}
struct swrt_ci_result {
    real matrix table, covariance, bootmean, draws, H, lower, upper, diag
    real scalar failed
}

struct swrt_data scalar swrt_prepare(real matrix W, real colvector d,
    real scalar p, string scalar hn, string scalar rn)
{
    struct swrt_data scalar o
    real scalar s
    real matrix T
    s=cols(W)-1
    if(s<1 | s>5 | rows(W)<s+2 | rows(d)!=s+1 | p<1 | p>s |
       sum(rowmissing(W)) | sum(rowmissing(d))) swrf_fail("Invalid complete-case sample or direction dimension.")
    o.L=sqrt(quadsum(d:^2));o.p=p
    if(o.L<=0 | o.L>=. | max(d[1..p])>0 | min(d[p+1..s+1])<0)
        swrf_fail("Direction must be finite, nonzero, input <=0, output >=0.")
    o.H=st_matrix(hn)
    if(rows(o.H)!=3 | cols(o.H)!=s | min(o.H)<=0 | sum(rowmissing(o.H)))
        swrf_fail("bandwidths() must be a finite positive 3 by s matrix.")
    if(rn=="") o.R=swrf_rotation(d/o.L)
    else o.R=st_matrix(rn)
    if(rows(o.R)!=s+1 | cols(o.R)!=s+1 | sum(rowmissing(o.R)))
        swrf_fail("basis() has invalid dimensions or entries.")
    if(max(abs(o.R*o.R'-I(s+1)))>=1e-10 | max(abs(o.R[s+1,.]'-d/o.L))>=1e-10)
        swrf_fail("basis() must be orthonormal with normalized direction as its last row.")
    T=W*o.R';o.Z=T[.,1..s];o.U=T[.,s+1]
    return(o)
}

real matrix swrt_targets(real matrix Z, string scalar name)
{
    real matrix T
    if(name=="") return(Z)
    T=st_matrix(name)
    if(rows(T)<1 | cols(T)!=cols(Z) | sum(rowmissing(T)))
        swrf_fail("at() must contain finite Z coordinates, one target per row.")
    return(T)
}

real colvector swrt_outside(real matrix Z, real matrix T)
{
    return(rowsum((T:<colmin(Z))+(T:>colmax(Z))):>0)
}

struct swrt_local_result scalar swrt_local(real matrix Z, real colvector Y,
    real rowvector h, real matrix T)
{
    struct swrt_local_result scalar o
    real matrix dz,A
    real colvector lw,w,sv,b
    real scalar i,n,s,ratio
    n=rows(Z);s=cols(Z);o.ok=0;o.badrow=0
    o.coef=J(rows(T),s+1,.);o.diag=J(rows(T),2,.)
    for(i=1;i<=rows(T);i++) {
        o.badrow=i;dz=(Z:-T[i,.]):/h
        if(sum(rowmissing(dz))) return(o)
        lw=-.5:*rowsum(dz:^2)
        if(sum(rowmissing(lw))) return(o)
        w=exp(lw:-max(lw));A=(J(n,1,1),dz):*sqrt(w)
        if(sum(rowmissing(A))) return(o)
        sv=svdsv(A);ratio=min(sv)/max(sv)
        o.diag[i,.]=(sum(w)^2/sum(w:^2),ratio)
        if(ratio>=. | ratio<1e-10) return(o)
        b=qrsolve(A,Y:*sqrt(w))
        if(sum(rowmissing(b))) return(o)
        o.coef[i,.]=(b[1],b[2..s+1]':/h)
    }
    o.ok=1;o.badrow=0
    return(o)
}

struct swrt_moment_result scalar swrt_moments(real matrix Z, real colvector U,
    real matrix H, real scalar L, real matrix T)
{
    struct swrt_moment_result scalar o
    struct swrt_local_result scalar train,a,b,c
    real colvector e
    real scalar s
    s=cols(Z);o.ok=0;o.badstage=1;o.badrow=0
    train=swrt_local(Z,U,H[1,.],Z)
    if(!train.ok) { o.badrow=train.badrow;return(o); }
    e=(U-train.coef[.,1]):/L
    if(sum(rowmissing((e,e:^2,e:^3)))) return(o)
    a=swrt_local(Z,U,H[1,.],T)
    if(!a.ok) { o.badrow=a.badrow;return(o); }
    o.badstage=2;b=swrt_local(Z,e:^2,H[2,.],T)
    if(!b.ok) { o.badrow=b.badrow;return(o); }
    o.badstage=3;c=swrt_local(Z,e:^3,H[3,.],T)
    if(!c.ok) { o.badrow=c.badrow;return(o); }
    o.moments=(a.coef[.,1],b.coef[.,1],c.coef[.,1])
    o.slopes=(a.coef[.,2..s+1],b.coef[.,2..s+1],c.coef[.,2..s+1])
    o.diag=(a.diag,b.diag,c.diag)
    o.ok=1;o.badstage=0;o.badrow=0
    return(o)
}

void swrt_assert_fit(struct swrt_moment_result scalar fit)
{
    if(!fit.ok) {
        st_local("swrf_stage",strofreal(fit.badstage));st_local("swrf_row",strofreal(fit.badrow))
        swrf_fail("Unsupported local design or nonfinite moment fit; no ridge or fallback is applied.")
    }
}

struct swrt_eval_result scalar swrt_evaluate(struct swrt_data scalar D,
    real matrix T, string scalar method)
{
    struct swrt_eval_result scalar o
    struct swrt_moment_result scalar f
    real matrix v,g1,g2,g3,gs,gm,gp,normal,mp,jac
    real colvector r3,ns,undef
    real scalar i,j,k,n,s,m,c3,factor
    n=rows(T);s=cols(T);m=s+1;c3=sqrt(2/pi())*(4-pi())/pi()
    f=swrt_moments(D.Z,D.U,D.H,D.L,T);swrt_assert_fit(f)
    v=swrf_recover(f.moments[.,1],f.moments[.,2],f.moments[.,3],D.L,method)
    if(sum(rowmissing(v))) swrf_fail("Nonfinite recovered point estimate.")
    r3=f.moments[.,3];g1=f.slopes[.,1..s];g2=f.slopes[.,s+1..2*s];g3=f.slopes[.,2*s+1..3*s]
    gs=J(n,s,.)
    for(i=1;i<=n;i++) {
        if(r3[i]<0) { factor=-1/(3*c3*v[i,4]^2);gs[i,.]=factor:*g3[i,.]; }
        else if(r3[i]>0 & method=="hms") { factor=1/(3*.016741474*v[i,4]^2);gs[i,.]=factor:*g3[i,.]; }
        else if(r3[i]>0) gs[i,.]=J(1,s,0)
    }
    gm=sqrt(2/pi()):*gs;gp=g1+D.L:*gm
    normal=(-gp,J(n,1,1))*D.R;ns=sqrt(rowsum(normal:^2))
    mp=J(n,D.p*(m-D.p),.);undef=J(n,1,0)
    for(k=1;k<=m-D.p;k++) {
        for(i=1;i<=n;i++) {
            if(ns[i]>=. | abs(normal[i,D.p+k])<=1e-10*ns[i]) { undef[i]=undef[i]+1;continue; }
            for(j=1;j<=D.p;j++) mp[i,(k-1)*D.p+j]=-normal[i,j]/normal[i,D.p+k]
        }
    }
    jac=J(n,m*s,.)
    for(i=1;i<=m;i++) for(j=1;j<=s;j++) jac[.,(i-1)*s+j]=D.R[j,i]:+D.R[m,i]:*gp[.,j]
    o.table=(v,T,(T,v[.,7])*D.R,(T,v[.,1])*D.R,g1,g2,g3,gs,gm,gp,
        (gm,J(n,1,0))*D.R,normal,mp,jac,r3:!=0,undef,swrt_outside(D.Z,T))
    o.diag=f.diag
    return(o)
}

// Exactly 31 columns; names are supplied by sw2023ref_ci.ado.
real rowvector swrt_interval(real rowvector theta, real matrix C,
    real scalar L, real scalar level)
{
    real rowvector out,g,points
    real scalar z,c3,cmean,lo,hi,gs,gm,se_sigma,se_mu,se_phi
    out=J(1,31,.);c3=sqrt(2/pi())*(4-pi())/pi();cmean=sqrt(2/pi())
    points=swrf_recover(theta[1],theta[2],theta[3],L,"svkz")
    out[1..7]=points[1..7]
    if(sum(rowmissing(C))) return(out)
    z=invnormal(.5+level/200)
    out[8]=sqrt(max((0,C[2,2])));out[9]=sqrt(max((0,C[3,3])))
    out[10..13]=(theta[2]-z*out[8],theta[2]+z*out[8],theta[3]-z*out[9],theta[3]+z*out[9])
    lo=out[12];hi=out[13]
    out[27]=lo>0;out[28]=hi<0
    if(lo<=0) {
        out[14..15]=((-min((hi,0))/c3)^(1/3),(-lo/c3)^(1/3))
        out[16..17]=cmean:*out[14..15]
    }
    // Restrict reporting of regular delta CIs to an entirely negative r3 CI.
    if(hi<0 & theta[3]<0) {
        gs=-1/(3*c3*points[4]^2);gm=cmean*gs
        se_sigma=abs(gs)*out[9];se_mu=abs(gm)*out[9]
        g=(1,0,L*gm);se_phi=sqrt(max((0,g*C*g')))
        out[18..23]=(points[4]-z*se_sigma,points[4]+z*se_sigma,
            points[5]-z*se_mu,points[5]+z*se_mu,points[7]-z*se_phi,points[7]+z*se_phi)
        out[24..26]=(se_sigma,se_mu,se_phi)
    }
    return(out)
}

struct swrt_ci_result scalar swrt_bootstrap(struct swrt_data scalar D,
    real matrix T, real scalar nu, real scalar B, real scalar level)
{
    struct swrt_ci_result scalar o
    struct swrt_moment_result scalar base,f
    real matrix X,C,v,limits
    real colvector ids,rr
    real scalar b,j,m,n,s,start
    n=rows(D.Z);s=cols(D.Z);m=rows(T)
    o.H=D.H;o.H[2..3,.]=D.H[2..3,.]:*n^(-nu/(s+4))
    base=swrt_moments(D.Z,D.U,o.H,D.L,T);swrt_assert_fit(base);o.diag=base.diag
    o.draws=J(B*m,8,.);o.failed=0
    for(b=1;b<=B;b++) {
        ids=floor(n:*runiform(n,1)):+1
        f=swrt_moments(D.Z[ids,.],D.U[ids],o.H,D.L,T)
        rr=((b-1)*m+1)::(b*m)
        o.draws[rr,1..2]=(J(m,1,b),(1::m))
        o.draws[rr,6..8]=(J(m,1,f.ok),J(m,1,f.badstage),J(m,1,f.badrow))
        if(f.ok) o.draws[rr,3..5]=f.moments
        else o.failed=o.failed+1
    }
    o.table=J(m,31,.);o.covariance=J(3*m,3,.);o.bootmean=J(m,3,.)
    o.lower=J(m,s+1,.);o.upper=J(m,s+1,.)
    for(j=1;j<=m;j++) {
        C=J(3,3,.)
        if(o.failed==0) {
            X=o.draws[selectindex(o.draws[.,2]:==j),3..5]
            C=variance(X);o.bootmean[j,.]=mean(X)
        }
        o.covariance[(3*j-2)..(3*j),.]=C
        o.table[j,.]=swrt_interval(base.moments[j,.],C,D.L,level)
        o.table[j,29..31]=(B-o.failed,o.failed,swrt_outside(D.Z,T[j,.]))
        if(o.table[j,22]<. & o.table[j,23]<.) {
            limits=(T[j,.],o.table[j,22])\(T[j,.],o.table[j,23])
            v=limits*D.R;o.lower[j,.]=colmin(v);o.upper[j,.]=colmax(v)
        }
    }
    return(o)
}

string scalar swrt_api_version()
{
    return("0.1.0")
}
end
