*! sw2023ref_eval 0.1.0 11oct2026 - original coordinates and local slopes
program define sw2023ref_eval, rclass
    version 16.1
    return clear
    syntax varlist(numeric min=1) [if] [in], INputs(varlist numeric min=1) ///
        FIXEDdirection(numlist) BANDwidths(name) [BASis(name) AT(name) ///
        METHod(string) GENerate(name)]
    if "`method'"=="" local method svkz
    if !inlist("`method'","svkz","hms") exit 198
    if "`at'"!="" & "`generate'"!="" {
        di as error "at() returns matrices; generate() applies only to the estimation sample."
        exit 198
    }
    if "`generate'"=="" local generate ev_
    local overlap : list varlist & inputs
    if "`overlap'"!="" {
        di as error "Inputs and outputs must be disjoint."
        exit 198
    }
    foreach opt in bandwidths basis at {
        if "``opt''"!="" confirm matrix ``opt''
    }
    marksample touse
    markout `touse' `inputs'
    local p : word count `inputs'
    local q : word count `varlist'
    local s=`p'+`q'-1
    local m=`s'+1
    quietly count if `touse'
    local n=r(N)
    if !inrange(`s',1,5) | `n'<`s'+2 exit 2001
    _sw2023ref_tools
    local suffixes r1 r2 r3 sigma_eta mu_eta sigma_noise phi wrong_skew zero_noise
    forvalues j=1/`s' {
        local suffixes `suffixes' z`j'
    }
    foreach kind in frontier average {
        forvalues i=1/`m' {
            local suffixes `suffixes' `kind'_w`i'
        }
    }
    foreach kind in dr1 dr2 dr3 dsigma dmu dphi {
        forvalues j=1/`s' {
            local suffixes `suffixes' `kind'_dz`j'
        }
    }
    foreach kind in dmu normal {
        forvalues i=1/`m' {
            local suffixes `suffixes' `kind'_w`i'
        }
    }
    forvalues k=1/`q' {
        forvalues j=1/`p' {
            local suffixes `suffixes' mp_y`k'_x`j'
        }
    }
    forvalues i=1/`m' {
        forvalues j=1/`s' {
            local suffixes `suffixes' jac_w`i'_z`j'
        }
    }
    local suffixes `suffixes' derivative_defined mp_undefined outside_bbox
    if "`at'"=="" {
        local outputs
        foreach v of local suffixes {
            confirm new variable `generate'`v'
            local outputs `outputs' `generate'`v'
        }
    }
    tempname D T fit RM HM DM TAB LEN TARGETS
    local swrf_reason "Unexpected numerical error."
    local swrf_stage input
    local swrf_row 0
    capture mata: `D'=swrt_prepare(st_data(.,tokens("`inputs' `varlist'"),"`touse'"),strtoreal(tokens("`fixeddirection'"))',`p',"`bandwidths'","`basis'");`T'=swrt_targets(`D'.Z,"`at'");`fit'=swrt_evaluate(`D',`T',"`method'")
    if _rc {
        local rc=_rc
        capture mata: mata drop `D' `T' `fit'
        di as error "Evaluation failed at stage `swrf_stage', row `swrf_row': `swrf_reason'"
        exit `rc'
    }
    if "`at'"=="" {
        foreach v of local outputs {
            quietly generate double `v'=.
        }
        mata: st_store(.,tokens("`outputs'"),"`touse'",`fit'.table)
    }
    else {
        mata: st_matrix("`TAB'",`fit'.table);st_matrix("`TARGETS'",`T')
        matrix colnames `TAB'=`suffixes'
        return matrix estimates=`TAB'
        return matrix at=`TARGETS'
    }
    mata: st_matrix("`RM'",`D'.R);st_matrix("`HM'",`D'.H);st_numscalar("`LEN'",`D'.L);st_matrix("`DM'",colmin(`fit'.diag))
    matrix colnames `DM'=r1_neff r1_ratio r2_neff r2_ratio r3_neff r3_ratio
    return matrix diagnostics=`DM'
    return matrix rotation=`RM'
    return matrix bandwidths=`HM'
    return scalar direction_norm=scalar(`LEN')
    return scalar N=`n'
    return scalar s=`s'
    return local variables "`outputs'"
    return local coordinate_order "`inputs' `varlist'"
    return local method "`method'"
    return local evaluation_version "0.1.0"
    return local inference_status "unavailable"
    mata: mata drop `D' `T' `fit'
    di as text "SW2023 coordinates and local-polynomial derivatives: N=`n', s=`s'."
    di as text "w order: `inputs' `varlist'. Marginal ratios are missing when the normal denominator is near zero."
end
