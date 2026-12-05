version 16.1
* Deterministic continuous-coordinate fixture for the point workflow.
* Run from any directory after installing sw2023ref_workflow.
preserve
clear
quietly set obs 648
quietly generate int cell = floor((_n-1)/24)
quietly generate byte block = floor(mod(_n-1,24)/3)
quietly generate byte slot = mod(_n-1,3)
quietly generate byte level = mod(floor(cell/3),3)
quietly generate double z1 = mod(cell,3)-1
quietly generate double z2 = level-1
quietly generate double z3 = floor(cell/9)-1
quietly generate double u = cond(block<8-level,cond(slot==0,-2,1),cond(slot==0,2,-1))
tempname R H Z0 T ranges N
matrix `R' = (1/sqrt(2),-1/sqrt(2),0,0 \ 0,0,1/sqrt(2),-1/sqrt(2) \ ///
    .5,.5,.5,.5 \ -.5,-.5,.5,.5)
matrix `H' = (.8,1.2,.9 \ .9,1,.7 \ 1.1,.75,1.3)
matrix `Z0' = (0,0,0)
local names x1 x2 y1 y2
forvalues j=1/4 {
    local name : word `j' of `names'
    quietly generate double `name' = `R'[1,`j']*z1+`R'[2,`j']*z2+`R'[3,`j']*z3+`R'[4,`j']*u
}
local settings inputs(x1 x2) fixeddirection(-1 -1 1 1) bandwidths(`H') basis(`R')

* Match the nine point outputs at all observations for both recovery rules.
foreach method in svkz hms {
    quietly sw2023ref y1 y2, `settings' method(`method') generate(p_)
    quietly sw2023ref_eval y1 y2, `settings' method(`method') generate(e_)
    foreach qty in r1 r2 r3 sigma_eta mu_eta sigma_noise phi wrong_skew zero_noise {
        assert abs(p_`qty'-e_`qty')<1e-11
    }
    drop p_* e_*
}

* The study target uses the very same Gaussian residual moment fit.
sw2023ref_eval y1 y2, `settings' method(svkz) at(`Z0')
matrix `T'=r(estimates)
matrix list r(diagnostics)
assert `T'[1,colnumb(`T',"outside_bbox")]==0
assert `T'[1,colnumb(`T',"mp_undefined")]==0
assert `T'[1,colnumb(`T',"derivative_defined")]==1
forvalues j=1/4 {
    assert abs(`T'[1,colnumb(`T',"frontier_w`j'")]-`T'[1,colnumb(`T',"phi")]*`R'[4,`j'])<1e-11
}
assert r(N)==648 & r(s)==3 & r(direction_norm)==2
tempname mean var third g q lambdaHN phiHN
scalar `mean'=`T'[1,colnumb(`T',"r1")]
scalar `var'=`T'[1,colnumb(`T',"r2")]
scalar `third'=`T'[1,colnumb(`T',"r3")]
assert abs(`mean')<1e-12 & abs(`var'-.5)<1e-12 & abs(`third'+.1875)<1e-12
forvalues axis=1/3 {
    assert abs(`T'[1,colnumb(`T',"dr1_dz`axis'")])<1e-12
}
assert abs(`T'[1,colnumb(`T',"dr3_dz2")]-.0625)<1e-12
assert abs(`T'[1,colnumb(`T',"dr3_dz1")])<1e-12 & abs(`T'[1,colnumb(`T',"dr3_dz3")])<1e-12

* Shape comparison uses the same direction, moments and fitted local derivatives.
* This fixture has strictly regular denominators over the whole gamma interval.
scalar `g'=(-`third')^(1/3)
scalar `q'=`var'/`g'^2
scalar `lambdaHN'=sqrt(2/_pi)/(sqrt(2/_pi)*(4/_pi-1))^(1/3)
scalar `phiHN'=`mean'+2*`lambdaHN'*`g'
assert abs(`phiHN'-`T'[1,colnumb(`T',"phi")])<1e-11
assert `q'>=(1-2/_pi)/(sqrt(2/_pi)*(4/_pi-1))^(2/3)
assert `q'>=3^(1/3)/2^(2/3)

matrix `ranges'=J(3,4,.)
forvalues i=1/3 {
    tempname lambda
    scalar `lambda'=cond(`i'==1,2^(-1/3),cond(`i'==2,3^(2/3)*2^(-1/3),`lambdaHN'))
    * Here grad(r1)=0 and only dr3/dz2 is nonzero, as separately checked.
    matrix `N'=`R'[4,1..4]+(2*`lambda'*.0625/(3*`g'^2))*`R'[2,1..4]
    assert `N'[1,1]<0 & `N'[1,2]<0 & `N'[1,3]>0 & `N'[1,4]>0
    matrix `ranges'[`i',1]=(`lambda',`mean'+2*`lambda'*`g',-`N'[1,1]/`N'[1,3],-`N'[1,2]/`N'[1,3])
    if `i'==3 {
        forvalues j=1/4 {
            assert abs(`N'[1,`j']-`T'[1,colnumb(`T',"normal_w`j'")])<1e-11
        }
    }
}
assert abs(`ranges'[3,3]-`T'[1,colnumb(`T',"mp_y1_x1")])<1e-11
assert abs(`ranges'[3,4]-`T'[1,colnumb(`T',"mp_y1_x2")])<1e-11
assert `ranges'[1,1]<`ranges'[3,1] & `ranges'[3,1]<`ranges'[2,1]
matrix rownames `ranges'=gamma_lower gamma_upper half_normal
matrix colnames `ranges'=lambda frontier y1_per_x1 y1_per_x2
display as text "The three rows use exactly the same Gaussian residual-moment fit."
matlist `ranges', format(%12.8f)

* Reversing U reverses local skewness while keeping the projected design.
forvalues j=1/4 {
    local name : word `j' of `names'
    quietly replace `name'=`name'-2*`R'[4,`j']*u
}
foreach method in svkz hms {
    quietly sw2023ref y1 y2, `settings' method(`method') generate(p_)
    quietly sw2023ref_eval y1 y2, `settings' method(`method') generate(e_)
    assert p_wrong_skew==1 & e_wrong_skew==1
    foreach qty in r1 r2 r3 sigma_eta mu_eta sigma_noise phi wrong_skew zero_noise {
        assert abs(p_`qty'-e_`qty')<1e-11
    }
    quietly sw2023ref_eval y1 y2, `settings' method(`method') at(`Z0')
    matrix `T'=r(estimates)
    assert `T'[1,colnumb(`T',"wrong_skew")]==1
    if "`method'"=="svkz" assert `T'[1,colnumb(`T',"mu_eta")]==0
    if "`method'"=="hms" assert `T'[1,colnumb(`T',"mu_eta")]>0
    drop p_* e_*
}
* Check that bandwidths selected by the point command can be replayed by eval.
clear
quietly set obs 40
quietly generate double x = 10+_n/30
quietly generate double y = 12+_n/20+sin(_n)/12
quietly sw2023ref y, inputs(x) fixeddirection(-1 1) bwselect(loo) ///
    multipliers(.8 1 1.2) generate(p_)
matrix `H'=r(bandwidths)
matrix `R'=r(rotation)
quietly sw2023ref_eval y, inputs(x) fixeddirection(-1 1) bandwidths(`H') basis(`R') generate(e_)
foreach qty in r1 r2 r3 sigma_eta mu_eta sigma_noise phi wrong_skew zero_noise {
    assert abs(p_`qty'-e_`qty')<1e-11
}
display "SELECTED_BANDWIDTH_REPLAY_VERIFIED"
restore
display "SW2023_POINT_WORKFLOW_VERIFIED"
