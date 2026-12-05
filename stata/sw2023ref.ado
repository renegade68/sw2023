*! sw2023ref 0.3.1 01oct2026 - independent fixed-H / scalar-grid LOO reference
program define sw2023ref, rclass
    version 16.1
    return clear
    syntax varlist(numeric min=1) [if] [in], INputs(varlist numeric min=1) ///
        FIXEDdirection(numlist) [BANDwidths(name) BWSelect(string) MULTipliers(numlist) ///
        BASis(name) METHod(string) GENerate(name)]
    if "`method'"=="" local method "svkz"
    if "`generate'"=="" local generate "ref_"
    if !inlist("`method'","svkz","hms") {
        di as error "method() must be svkz or hms."
        exit 198
    }
    if ("`bandwidths'"=="" & "`bwselect'"=="") | ("`bandwidths'"!="" & "`bwselect'"!="") {
        di as error "Specify exactly one of bandwidths(matrix) or bwselect(loo)."
        exit 198
    }
    if ("`bwselect'"!="" & "`bwselect'"!="loo") | ("`multipliers'"!="" & "`bwselect'"!="loo") {
        di as error "Only bwselect(loo) is available; multipliers() requires it."
        exit 198
    }
    local overlap : list varlist & inputs
    local p : word count `inputs'
    local q : word count `varlist'
    local s=`p'+`q'-1
    local nd : word count `fixeddirection'
    if "`overlap'"!="" | !inrange(`s',1,5) | `nd'!=`s'+1 {
        di as error "Require disjoint inputs/outputs, s=p+q-1 in 1..5, and a complete fixed direction."
        exit 198
    }
    marksample touse
    markout `touse' `inputs'
    quietly count if `touse'
    local n=r(N)
    if `n'<`s'+2 {
        di as error "At least s+2 complete observations are required."
        exit 2001
    }
    if "`bandwidths'"!="" {
        capture confirm matrix `bandwidths'
        if _rc {
            di as error "bandwidths() must name a 3 by s matrix of positive finite values."
            exit 198
        }
    }
    if "`basis'"!="" {
        capture confirm matrix `basis'
        if _rc {
            di as error "basis() matrix not found."
            exit 198
        }
    }
    local outputs
    foreach suffix in r1 r2 r3 sigma_eta mu_eta sigma_noise phi wrong_skew zero_noise {
        local v `generate'`suffix'
        capture confirm new variable `v'
        if _rc {
            di as error "Output name invalid or already present: `v'"
            exit 198
        }
        local outputs `outputs' `v'
    }
    local swrf_loaded_version ""
    capture quietly mata: st_local("swrf_loaded_version",swrf_api_version())
    local swrf_version_rc=_rc
    if `swrf_version_rc' {
        capture quietly mata: swrf_base((0\1\2))
        if !_rc {
            di as error "sw2023ref ado/Mata version mismatch: expected 0.3.1; an unversioned legacy core is loaded."
            di as error "Save your work and restart Stata. Install matching ado and Mata files; do not clear Mata during your work."
            exit 499
        }
        quietly findfile sw2023ref.mata
        quietly do "`r(fn)'"
        capture quietly mata: st_local("swrf_loaded_version",swrf_api_version())
        local swrf_version_rc=_rc
    }
    if `swrf_version_rc' | "`swrf_loaded_version'"!="0.3.1" {
        di as error "sw2023ref ado/Mata version mismatch: expected 0.3.1; loaded marker is missing or incompatible (`swrf_loaded_version')."
        di as error "Save your work and restart Stata. Install matching ado and Mata files; do not clear Mata during your work."
        exit 499
    }
    tempname d dn R H W fit HM RM DM DNM G auto H0 SM C1 C2 C3
    mata: `d'=strtoreal(tokens("`fixeddirection'"))'
    mata: `dn'=sqrt(quadsum(`d':^2))
    capture mata: assert(`dn'>0 & `dn'<. & max(`d'[1..`p'])<=0 & min(`d'[`p'+1..`s'+1])>=0 & !sum(rowmissing(`d')))
    if _rc {
        capture mata: mata drop `d' `dn'
        di as error "Direction must be finite and nonzero; input entries <=0 and output entries >=0."
        exit 198
    }
    if "`bandwidths'"!="" {
        mata: `H'=st_matrix("`bandwidths'")
        capture mata: assert(rows(`H')==3 & cols(`H')==`s' & min(`H')>0 & !sum(rowmissing(`H')))
        if _rc {
            capture mata: mata drop `d' `dn' `H'
            di as error "bandwidths() requires 3 by s positive finite entries: rows r1,r2,r3."
            exit 198
        }
    }
    else {
        mata: `H'=J(3,`s',.)
        if "`multipliers'"=="" {
            mata: `G'=10:^(-1:+(0::20):/10)
        }
        else {
            mata: `G'=strtoreal(tokens("`multipliers'"))'
        }
        capture mata: assert(swrf_grid_ok(`G'))
        if _rc {
            capture mata: mata drop `d' `dn' `H' `G'
            di as error "multipliers() requires 1..101 positive finite values in strictly increasing order."
            exit 198
        }
    }
    if "`basis'"!="" {
        mata: `R'=st_matrix("`basis'")
    }
    else {
        mata: `R'=swrf_rotation(`d'/`dn')
    }
    capture mata: assert(rows(`R')==`s'+1 & cols(`R')==`s'+1 & !sum(rowmissing(`R')))
    if !_rc capture mata: assert(max(abs(`R'*`R''-I(`s'+1)))<1e-10 & max(abs(`R'[`s'+1,.]'-`d'/`dn'))<1e-10)
    if _rc {
        capture mata: mata drop `d' `dn' `H' `R'
        di as error "basis() must be orthonormal with normalized direction as last row."
        exit 198
    }
    mata: `W'=st_data(.,tokens("`inputs' `varlist'"),"`touse'")*`R''
    local swrf_stage "initialization"
    local swrf_row "0"
    local swrf_reason "Unexpected numerical error."
    if "`bwselect'"=="loo" {
        capture mata: `auto'=swrf_autofit(`W'[.,1..`s'],`W'[.,`s'+1],`dn',"`method'",`G');`H'=`auto'.H;`fit'=swrf_fit(`W'[.,1..`s'],`W'[.,`s'+1],`H',`dn',"`method'")
    }
    else {
        capture mata: `fit'=swrf_fit(`W'[.,1..`s'],`W'[.,`s'+1],`H',`dn',"`method'")
    }
    if _rc {
        local rc=_rc
        capture mata: mata drop `d' `dn' `H' `R' `W' `fit'
        capture mata: mata drop `G' `auto'
        di as error "sw2023ref failed at `swrf_stage', sample row `swrf_row': `swrf_reason'"
        exit `rc'
    }
    foreach v of local outputs {
        quietly generate double `v'=.
    }
    mata: st_store(.,tokens("`outputs'"),"`touse'",`fit'.values)
    mata: st_matrix("`HM'",`H');st_matrix("`RM'",`R');st_matrix("`DM'",`fit'.diagnostics);st_numscalar("`DNM'",`dn')
    matrix rownames `HM'=r1 r2 r3
    matrix rownames `DM'=r1 r2 r3
    matrix colnames `DM'=min_neff min_singular_ratio
    return matrix bandwidths=`HM'
    return matrix rotation=`RM'
    return matrix diagnostics=`DM'
    return scalar direction_norm=scalar(`DNM')
    return scalar N=`n'
    return scalar s=`s'
    return local method "`method'"
    if "`bwselect'"=="loo" {
        mata: st_matrix("`H0'",`auto'.h0);st_matrix("`SM'",`auto'.selection);st_matrix("`C1'",`auto'.cv1);st_matrix("`C2'",`auto'.cv2);st_matrix("`C3'",`auto'.cv3)
        matrix rownames `SM'=r1 r2 r3
        matrix colnames `SM'=index multiplier lower upper eligible
        foreach C in `C1' `C2' `C3' {
            matrix colnames `C'=multiplier cv supported full_ratio loo_ratio full_neff loo_neff
        }
        return matrix h0=`H0'
        return matrix selection=`SM'
        return matrix cv_r1=`C1'
        return matrix cv_r2=`C2'
        return matrix cv_r3=`C3'
        return scalar bandwidth_exponent=1/(`s'+4)
        return local criterion "loo_scalar_grid"
        return local bandwidth_scope "independent_bounded_grid_not_author_optimizer"
    }
    else return local criterion "fixed_bandwidth"
    return local implementation "independent_source_aligned_reference"
    return local implementation_version "0.3.1"
    return local mata_api_version "0.3.1"
    return local inference_status "unavailable"
    return local result_scope "research_point_estimates"
    mata: mata drop `d' `dn' `H' `R' `W' `fit'
    capture mata: mata drop `G' `auto'
    di as text "SW2023 independent reference: N=`n', s=`s', method=`method'."
    di as text "Point estimates only; no inference. LOO uses an independently specified finite scalar grid."
end
