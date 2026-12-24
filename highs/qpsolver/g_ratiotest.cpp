/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    This file is part of the HiGHS linear optimization suite           */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
#include "qpsolver/g_solver.hpp"

void AsmSolver::ratio1(const double tol, const double denom, const double lower,
                       const double upper, const double oldval, const double newval, double& alpha){
    double bound; // checking bounds arent inf may avoid FLOPs below
    if ( denom < - tol && lower > -kHighsInf ) bound = lower;
    else if ( denom > tol && upper < kHighsInf ) bound = upper;
    else return;
    alpha = std::min( alpha, ( bound - oldval ) / denom );
    return;
}

bool AsmSolver::ratiotest_pass1(){
    double alphatemp = this->alpha_relaxed_;
    const double tol = 10 * this->options_.factor_pivot_tolerance;
    for (HighsInt i {0}; i < this->Q_.dim_; i++){ // loop through variables
        //if ( this->var_status_[i] == AsmBasisStatus::kFreeInBasis || this->var_status_[i] == AsmBasisStatus::kInactive ){
            this->ratio1(tol, this->step_[i], this->lp_relaxed_.col_lower_[i], this->lp_relaxed_.col_upper_[i],
                        this->solution_.col_value[i], this->newvarvals_[i], this->alpha_relaxed_);
        //}
    }
    for (HighsInt i {0}; i < this->lp_.num_row_; i++){ // loop through constraints
        //assert( this->con_status_[i] != AsmBasisStatus::kFreeInBasis );
        //if ( this->con_status_[i] == AsmBasisStatus::kInactive ){ // constraints should never be freeinbasis
            this->ratio1(tol, this->newconpivots_[i], this->lp_relaxed_.row_lower_[i], this->lp_relaxed_.row_upper_[i],
                        this->solution_.row_value[i], this->newconvals_[i], this->alpha_relaxed_);
        //}
    }
    if ( alpha_relaxed_ != alphatemp ){
        return true; // a constraint has been hit
    } else if ( this->alpha_relaxed_ == kHighsInf ) this->model_status_ = HighsModelStatus::kUnbounded;
    // case in which alpha_relaxed == 1 after ratio test is here
    return false;
}

void AsmSolver::ratio2(double& max_pivot, const double denom, const double lower, const double upper,
                       const double oldval, const double alphamax, double& alpha,
                       const HighsInt idx, HighsInt& newactive_idx, AsmBasisStatus& newactive_status){
    double bound;
    if ( denom < - std::abs( max_pivot ) ) bound = lower;
    else if ( denom > std::abs( max_pivot ) ) bound = upper;
    else return;
    double alpha_here = ( bound - oldval ) / denom;
    if ( alpha_here <= alphamax ){
        newactive_idx = idx;
        max_pivot = std::abs( denom );
        alpha = alpha_here;
        if ( lower == upper ) newactive_status = AsmBasisStatus::kEquality;
        else if ( denom < 0 ) newactive_status = AsmBasisStatus::kLower;
        else newactive_status = AsmBasisStatus::kUpper;
    }
}

void AsmSolver::ratiotest_pass2(){
    double max_pivot = 0;
    for (HighsInt i {0}; i < this->Q_.dim_; i++){ // loop through variables
        //if ( this->var_status_[i] == AsmBasisStatus::kInactive || this->var_status_[i] == AsmBasisStatus::kFreeInBasis ){ // (inactive likely more frequent than free in basis)
            this->ratio2(max_pivot, this->step_[i], this->lp_.col_lower_[i], this->lp_.col_upper_[i],
                         this->solution_.col_value[i], this->alpha_relaxed_, this->alpha_,
                         i + this->lp_.num_row_, this->newactive_idx_, this->newactive_status_);
        //}
    }
    for (HighsInt i {0}; i < this->lp_.num_row_; i++){ // loop through constraints
        //if ( this->con_status_[i] == AsmBasisStatus::kInactive ){ // constraints should never be freeinbasis
            this->ratio2(max_pivot, this->newconpivots_[i], this->lp_.row_lower_[i], this->lp_.row_upper_[i],
                        this->solution_.row_value[i], this->alpha_relaxed_, this->alpha_,
                        i, this->newactive_idx_, this->newactive_status_);
        //}
    }
    assert(max_pivot > this->options_.factor_pivot_tolerance);
    this->alpha_ = std::max( this->alpha_, 0. );
    return;
}

void AsmSolver::cleanOutActive(){ // set zero movement for those active constraints or bounds
    for (HighsInt i {0}; i < this->relaxed_iloc_; i++){
        if ( this->basis_idxs_[i] < this->lp_.num_row_ ) this->newconpivots_[ this->basis_idxs_[i] ] = 0.;
        else this->step_[ this->basis_idxs_[i] - this->lp_.num_row_ ] = 0.;
    } // do not zero out the recently relaxed constraint. if relaxed_iloc_ == -1, loops still work
    for (HighsInt i {this->relaxed_iloc_ + 1}; i < this->rangsp_dim_; i++){
        if ( this->basis_idxs_[i] < this->lp_.num_row_ ) this->newconpivots_[ this->basis_idxs_[i] ] = 0.;
        else this->step_[ this->basis_idxs_[i] - this->lp_.num_row_ ] = 0.;
    }
}

void AsmSolver::refine(){
    // perform refinement of step on active constraints
    // compute A^T \s for the active constraints. Should be null, but won't be because of FPA.
    std::vector<double> residual(this->Q_.dim_);
    for (HighsInt i {0}; i < this->rangsp_dim_; i++){
        const HighsInt idx = this->basis_idxs_[i];
        if ( idx < this->lp_.num_row_ ){ // compute product with corresponding row of A^T
            assert( this->lp_.a_matrix_.isRowwise() );
            double sum {0.};
            for (HighsInt j { this->lp_.a_matrix_.start_[idx] };
                j < this->lp_.a_matrix_.start_[ idx + 1 ]; j++ ){
                sum += this->lp_.a_matrix_.value_[j] * this->step_[ this->lp_.a_matrix_.index_[j] ];
            }
            residual[i] = sum;
        } else residual[i] = this->step_[idx - this->lp_.num_row_];
    }
    if ( this->relaxed_iloc_ != -1 ) residual[ this->relaxed_iloc_ ] = 0.;
    // then project onto rangespace with a solve of B^T x = [ A^T\s | 0 ]
    this->HBtran( residual );
    // and finally subtract from original \s
    for (HighsInt i {0}; i < this->Q_.dim_; i++){
        this->step_[i] -= residual[i];
    }
    return;
}

void AsmSolver::ratiotest(){
    // assumes this->newvarvals are already computed (due to differences between major and minor loop)
    this->lp_.a_matrix_.product(this->newconvals_, this->newvarvals_); // a_i^T x_{k+1}
    this->lp_.a_matrix_.product(this->newconpivots_, this->step_); // a_i^T \s
    this->cleanOutActive(); // TODO find another way to skip active constraints in checks for ratio tests
    if ( this->ratiotest_pass1() ){
        this->ratiotest_pass2(); // if we meet a constraint
        if ( this->getAsmBasisStatus(this->newactive_idx_) == this->newactive_status_ ){
            // cannot activate constraint at where it's already active
            highsLogDev(this->options_.log_options, HighsLogType::kError, "Constraint activated with ratiotest is already active."); // TODO add constraint info
            this->model_status_ = HighsModelStatus::kSolveError;
            return;
        }
    } else this->alpha_ = this->alpha_relaxed_;
    // TODO unnecessary computations are done here if we are in minor loop
    // TODO what if alpha is null?
    if ( this->alpha_ < kHighsInf ){ // take step only if not unbounded
        this->compute_varvals(this->alpha_, this->solution_.col_value);
        this->lp_.a_matrix_.product(this->solution_.row_value, this->solution_.col_value); // a_i^T x_{k+1}
    }
    return;
}