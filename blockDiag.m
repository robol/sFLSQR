classdef blockDiag
  %blockDiag class
  %  A blockDiag object is used to represent a block diagonal matrix
  %
  %  The blockDiag_mat class has inputs:
  %   n             - dimension of each image (n x n )
  %   Amat          - cell with matrices (assume all matrices are the same
  %   size)
  %
  %  Calling Syntax:
  %
  
  properties
    n
    Amat
    transpose
  end
  
  methods
    function P = blockDiag(varargin) % Constructor
      switch nargin
        case 0
          P.transpose = false;
          P.n = [];
          P.Amat = [];
        case 1
          if isa(varargin{1}, 'blockDiag_mat')
            P = varargin{1};
          else
            error('Incorrect input arguments')
          end
        case 2
          P.transpose = false;
          P.n = varargin{1};
          P.Amat = varargin{2};            
        otherwise
          error('Incorrect number of input arguments')
      end
    end
    
    
    function P = ctranspose(P) % Overload transpose
      if P.transpose == 0
        P.transpose = 1;
      else
        P.transpose = 0;
      end
    end
    
    function y = mtimes(arg1, arg2) % Overload matrix vector multiplicaiton
      %   Implement B*s and B'*s for blockDiag_mat object B and "vector" s.
      
      if ( isa( arg1, 'blockDiag' ) )
        % check to see of arg2 is a scalar
        if (( isa ( arg2, 'double' )) && (length(arg2)==1))
          error('Not implemented yet')
        else
          %  Check to see if arg2 is not a vector
          if prod(size(arg2)) ~= length(arg2)
            disp('Warning:blockDiag/mtimes assumes input is a vector')
          end
          s = arg2(:);
          mm = size(arg1.Amat{1},1);
          nt = length(arg1.Amat);
          
          if arg1.transpose
            s = reshape(s, mm, nt);
            
            y = zeros(arg1.n*arg1.n,nt);
            for m = 1:nt
              g = arg1.Amat{m}' * s(:,m);
              y(:,m) = g(:);
            end
            y = y(:);
            
          else
            % Matrix times vector multiplication
            s = arg2(:);
            s = reshape(s,arg1.n*arg1.n,nt);
            y = zeros(mm,nt);
            for m = 1:nt
              g = arg1.Amat{m}*(s(:,m));
              y(:,m) =  g(:);
            end
            y = y(:);
          end
        end
        
      elseif (( isa(arg1, 'double')) && (length(arg1)==1))
        % check to see of arg1 is a scalar
        %                 y = arg2;
        %                 y.tau = y.tau/arg1;
        
        error('Multiplication is not implemented.')
      else
        error('Multiplication is not implemented.')
      end
    end
    
    function varargout = size( arg1, dim ) % Overload size for blockDiag_mat object
      d(1) = size(arg1.Amat{1},1)*length(arg1.Amat);
      d(2) = arg1.n * arg1.n *length(arg1.Amat);
      
      if nargout == 1 || nargout == 0
        if nargin > 1
          varargout{1} = d(dim);
        else
          varargout{1} = d;
        end
      else
        varargout{1} = d(1);
        varargout{2} = d(2);
      end
    end
    
  end % methods
end % classdef

